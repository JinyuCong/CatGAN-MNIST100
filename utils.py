import random
import numpy as np
import torch
import logging
import os
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.colors import LinearSegmentedColormap
from torchvision.utils import save_image

from config import cfg

PLOT_COLORS = ["#8A1538", "#D95D70", "#B13551", "#F0A0A9"]
CONFUSION_CMAP = LinearSegmentedColormap.from_list(
    "catgan_red", ["#FFF5F5", "#F8B4B4", "#D95D70", PLOT_COLORS[0]]
)
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42,
    "axes.titlesize": 9, "axes.titlecolor": PLOT_COLORS[0], "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
})

def seed_everything(seed: int, deterministic: bool = True):
    """Fixe la graine utilisée pendant l'entraînement : avec la même graine, 
    les paramètres du modèle et les résultats sont quasiment identiques

    Args:
        seed (int, optional): Graine
        deterministic (bool, optional): Rendre cudnn déterministe ou non
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # Fixe la graine de tous les GPU en multi-GPU

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


def get_logger(name: str, log_dir: str = None) -> logging.Logger:
    """
    Créer et configurer un logger

    Comportement :
      - Affichage simultané sur la console (StreamHandler)
      - Si log_dir est fourni, écriture également dans un fichier (FileHandler)
      - Format : [heure] [niveau] message
    """
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    handler = logging.StreamHandler()
    handler.setLevel(logging.DEBUG)

    formatter = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)

    if log_dir:
        from logging.handlers import RotatingFileHandler
        os.makedirs(log_dir, exist_ok=True)
        file_handler = RotatingFileHandler(
            os.path.join(log_dir, f"{name}.log"),
            maxBytes=5*1024*1024, backupCount=3
        )
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


ENTROPY_KEYS = ["H_marg_real", "H_marg_fake", "H_real", "H_fake"]


def save_json(obj, path: str) -> None:
    """Enregistre un objet (dict / list) au format JSON, en créant le dossier si besoin"""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def load_json(path: str):
    """Charge un fichier JSON"""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def plot_acc_comparison(accs: dict[str, list[float]], path: str) -> None:
    """Diagramme en barres : accuracy de test de chaque méthode (moyenne +- écart-type sur les graines)

    Args:
        accs (dict[str, list[float]]): {nom de la méthode: [acc de chaque graine]}
        path (str): Chemin du fichier image
    """
    names = list(accs.keys())
    means = [np.mean(accs[n]) * 100 for n in names]
    stds = [np.std(accs[n]) * 100 for n in names]

    plt.figure(figsize=(4, 4))
    plt.bar(names, means, yerr=stds, capsize=6, color=PLOT_COLORS[:len(names)])
    plt.ylabel("Bonnes classifications (%)")
    plt.ylim(min(means) - 10, 100)
    plt.title("MNIST, 100 étiquettes")
    plt.tight_layout()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    plt.savefig(path, dpi=200)
    plt.close()


def plot_entropy_curves(histories: list[dict[str, list[float]]], path: str, num_classes: int = 10) -> None:
    """Courbes : évolution des quatre entropies au fil des epochs (moyenne sur les graines)

    Args:
        histories (list[dict[str, list[float]]]): une entrée par graine, {nom de l'entropie: [valeur à chaque epoch]}
        path (str): Chemin du fichier image
        num_classes (int, optional): Nombre de classes, pour tracer la borne supérieure log K
    """
    plt.figure(figsize=(8, 4))
    for key, color, style in zip(ENTROPY_KEYS, PLOT_COLORS, ["-", "--", "-.", ":"]):
        mean = np.mean([h[key] for h in histories], axis=0)  # moyenne sur les graines
        plt.plot(range(1, len(mean) + 1), mean, label=key, color=color, linestyle=style)
    plt.axhline(np.log(num_classes), color="gray", ls=":", label=f"log {num_classes}")
    plt.xlabel("Époque")
    plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))  # epochs entières uniquement
    plt.ylabel("Entropie (nats)")
    plt.legend(loc="upper left", bbox_to_anchor=(1.02, 1))
    plt.tight_layout()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    plt.savefig(path, dpi=200)
    plt.close()
    

def plot_entropy_panels(histories: list[dict[str, list[float]]], path: str, num_classes: int = 10) -> None:
    """Deux panneaux : entropies conditionnelles (gauche) et entropies marginales (droite),
    images réelles vs images générées.
    Courbe = moyenne sur les exécutions ; bande = +- un écart-type descriptif (diviseur N).

    Args:
        histories (list[dict[str, list[float]]]): une entrée par exécution, {nom de l'entropie: [valeur à chaque epoch]}
        path (str): Chemin du fichier image
        num_classes (int, optional): Nombre de classes, pour tracer la borne théorique log K
    """
    def fr(v: float, nd: int) -> str:
        # nombre au format français (virgule décimale), sans zéros inutiles
        return f"{v:.{nd}f}".rstrip("0").rstrip(".").replace(".", ",")

    def stats(key: str):
        arr = np.array([h[key] for h in histories])  # (exécutions, époques)
        return arr.mean(axis=0), arr.std(axis=0)  # std avec diviseur N

    log_k = np.log(num_classes)
    n_epochs = len(histories[0][ENTROPY_KEYS[0]])
    epochs = np.arange(1, n_epochs + 1)
    xticks = sorted({1, 3, 5, 7, n_epochs})  # 1, 3, 5, 7, 10 pour 10 époques

    panels = [
        ("Entropies conditionnelles", "H_real", "H_fake",
         [0, 0.5, 1, 1.5, 2], [fr(v, 1) for v in [0, 0.5, 1, 1.5, 2]] , fr(log_k, 1)),
        ("Entropies marginales", "H_marg_real", "H_marg_fake",
         [2.25, 2.27, 2.29], [fr(v, 2) for v in [2.25, 2.27, 2.29]], fr(log_k, 3)),
    ]
    series = [("Images réelles", "-", PLOT_COLORS[0]), ("Images générées", "--", PLOT_COLORS[1])]

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    for ax, (title, key_real, key_fake, yticks, ylabels, log_label) in zip(axes, panels):
        for (label, style, color), key in zip(series, [key_real, key_fake]):
            mean, std = stats(key)
            ax.plot(epochs, mean, color=color, linestyle=style, linewidth=1.8, label=label)
            ax.fill_between(epochs, mean - std, mean + std, color=color, alpha=0.2, linewidth=0)
        ax.axhline(log_k, color="gray", ls="--", lw=0.8)  # borne théorique log K
        ax.set_yticks(yticks + [log_k])
        ax.set_yticklabels(ylabels + [log_label])
        ax.set_xticks(xticks)
        ax.set_xlim(1, n_epochs)
        ax.grid(True, color="0.9", linewidth=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(title)
        ax.set_xlabel("Époque")
        ax.set_ylabel("Entropie (nats)")
        ax.legend(loc="center right")
    axes[0].set_ylim(0, log_k + 0.05)
    axes[1].set_ylim(2.25, log_k + 0.005)

    fig.tight_layout()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_confusion(cm: list[list[int]], path: str, title: str = "") -> None:
    """Matrice de confusion sur le jeu de test (une exécution)

    Args:
        cm (list[list[int]]): Matrice K x K, cm[i][j] = nombre d'images de classe i prédites j
        path (str): Chemin du fichier image
        title (str, optional): Titre de la figure
    """
    cm = np.array(cm)
    k = len(cm)

    plt.figure(figsize=(5, 5))
    plt.imshow(cm, cmap=CONFUSION_CMAP, vmin=0)
    plt.colorbar(label="Nombre d'images", fraction=0.046, pad=0.04)
    for i in range(k):
        for j in range(k):
            # texte blanc sur les cases foncées, noir sinon
            color = "white" if cm[i, j] > cm.max() / 2 else "black"
            plt.text(j, i, cm[i, j], ha="center", va="center", fontsize=7, color=color)
    plt.xticks(range(k))
    plt.yticks(range(k))
    plt.xlabel("Classe prédite")
    plt.ylabel("Classe réelle")
    plt.title(title)
    plt.tight_layout()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    plt.savefig(path, dpi=200)
    plt.close()


@torch.no_grad()
def save_generated_samples(gen: torch.nn.Module, fixed_z: torch.Tensor, path: str, nrow: int = 8) -> None:
    """Enregistre une grille d'images générées à partir d'un bruit fixe.
    Utiliser le même fixed_z à chaque epoch permet de suivre l'évolution du générateur.

    Args:
        gen (torch.nn.Module): Générateur
        fixed_z (torch.Tensor): Bruit fixe, forme (N, z_dim), par ex. N = 64
        path (str): Chemin du fichier .png
        nrow (int, optional): Nombre d'images par ligne
    """
    was_training = gen.training
    gen.eval()
    imgs = gen(fixed_z)
    gen.train(was_training)

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    save_image(imgs, path, nrow=nrow, padding=2, pad_value=1.0)


def make_plots(results_dir: str = "results/", fig_dir: str = "figures/", num_classes: int = 10,
               sampling_seeds: list[int] = cfg.data.sampling_seeds, train_seeds: list[int] = cfg.train.train_random_seeds) -> None:
    """Lit les JSON enregistrés pendant l'entraînement et trace les figures (accuracy, entropies, matrices de confusion).
    Les fichiers absents sont ignorés (par ex. si la baseline n'a pas encore été lancée).
    Les graines doivent être celles de l'entraînement, pour nommer les matrices de confusion.
    """
    accs = {}
    for name, fname in [("Baseline", "baseline_acc.json"), ("CatGAN", "catgan_acc.json")]:
        p = os.path.join(results_dir, fname)
        if os.path.exists(p):
            accs[name] = load_json(p)
    if accs:
        plot_acc_comparison(accs, os.path.join(fig_dir, "acc_comparison.png"))

    # sauvegarder les courbes d'entropies
    p = os.path.join(results_dir, "catgan_history.json")
    if os.path.exists(p):
        plot_entropy_curves(load_json(p), os.path.join(fig_dir, "entropy_curves.png"), num_classes)
        plot_entropy_panels(load_json(p), os.path.join(fig_dir, "entropy_panels.png"), num_classes)
    
    # sauvegarder les matrices de confusion pour GAN
    p = os.path.join(results_dir, "catgan_cm.json")
    if os.path.exists(p):
        accs_gan = load_json(os.path.join(results_dir, "catgan_acc.json"))
        runs = [(s, t) for s in sampling_seeds for t in train_seeds]
        for (s, t), cm, acc in zip(runs, load_json(p), accs_gan):
            plot_confusion(cm, os.path.join(fig_dir, "confusion", f"s{s}_t{t}.png"),
                           f"Graines ({s}, {t}) : {acc * 100:.2f} %".replace(".", ","))
