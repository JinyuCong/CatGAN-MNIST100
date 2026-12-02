from train import train_baseline, train_cat_gan
from utils import make_plots
from config import cfg, apply_args
import argparse

def main():
    d, m, t = cfg.data, cfg.model, cfg.train
    parser = argparse.ArgumentParser()

    # Données
    parser.add_argument("--dataset-name", type=str, default=d.dataset_name, help="Nom du jeu de données")
    parser.add_argument("--num-classes", type=int, default=d.num_classes, help="Nombre de classes du jeu de données")
    parser.add_argument("--n-per-class", type=int, default=d.n_per_class, help="Nombre d'échantillons étiquetés par classe")
    parser.add_argument("--sampling-seeds", type=int, nargs="+", default=d.sampling_seeds, help="Graines d'échantillonnage, ex. --sampling-seeds 0 1 2")

    # Modèle
    parser.add_argument("--z-dim", type=int, default=m.z_dim, help="Dimensions du bruit utilisé pour générer des images dans le générateur")
    parser.add_argument("--noise-std", type=float, default=m.noise_std, help="Écart-type du bruit gaussien ajouté dans le discriminateur")

    # Entraînement
    parser.add_argument("--batch-size", type=int, default=t.batch_size, help="Taille des batchs")
    parser.add_argument("--device", type=str, default=t.device, help="cuda ou cpu")
    parser.add_argument("--baseline-epochs", type=int, default=t.baseline_epochs, help="Cycles d'entraînement de la baseline")
    parser.add_argument("--gan-epochs", type=int, default=t.gan_epochs, help="Cycles d'entraînement de CatGAN")
    parser.add_argument("--train-random-seeds", type=int, nargs="+", default=t.train_random_seeds, help="Graines d'entraînement, ex. --train-random-seeds 3 4 5")
    parser.add_argument("--baseline-lr", type=float, default=t.baseline_lr, help="Taux d'apprentissage de la baseline")
    parser.add_argument("--gan-lr", type=float, default=t.gan_lr, help="Taux d'apprentissage de CatGAN")
    parser.add_argument("--beta1", type=float, default=t.beta1, help="beta1 d'Adam pour CatGAN")
    parser.add_argument("--beta2", type=float, default=t.beta2, help="beta2 d'Adam pour CatGAN")
    parser.add_argument("--ce-lambda", type=float, default=t.ce_lambda, help="Coefficient du terme d'entropie croisée sur les données étiquetées")
    parser.add_argument("--results-dir", type=str, default=t.results_dir, help="Dossier des résultats JSON")
    parser.add_argument("--fig-dir", type=str, default=t.fig_dir, help="Dossier des figures")
    parser.add_argument("--sample-epochs", type=int, nargs="+", default=t.sample_epochs, help="Epochs où l'on enregistre des images générées")

    args = parser.parse_args()
    apply_args(cfg, args)  # modifie l'instance partagée cfg, vue aussi par train.py / model.py / prepare_dataset.py

    train_baseline()
    train_cat_gan()
    make_plots(cfg.train.results_dir, cfg.train.fig_dir, cfg.data.num_classes,
               cfg.data.sampling_seeds, cfg.train.train_random_seeds)


if __name__ == "__main__":
    main()
