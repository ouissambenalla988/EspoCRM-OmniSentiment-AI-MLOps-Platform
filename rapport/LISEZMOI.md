# Rapport OmniSentiment — sources LaTeX

## Compiler

Depuis ce dossier (MiKTeX ou TeX Live) :

```
pdflatex main.tex
pdflatex main.tex      # 2e passe : table des matieres et references
```

Le PDF produit est `main.pdf`.

## Ajouter les captures d'ecran

Les images sont lues depuis `../images/`. Tant qu'un fichier est absent, le
rapport affiche un cadre gris indiquant le nom attendu — le document compile
quand meme. Il suffit de deposer l'image au bon nom et de recompiler.

Deja presentes :

| Fichier | Emplacement dans le rapport |
|---|---|
| `ensam.png` | couverture, logo haut gauche |
| `logo_umi_ensam.png` | couverture, logo haut droite |
| `grafana_monitoring.png` | ch. 9 — tableau de bord Grafana |
| `espocrm_tickets.jpg` | ch. 8 — liste des tickets |
| `espocrm_ticket_view.jpg` | ch. 8 — detail d'un ticket |

A fournir (cadres gris pour l'instant) :

| Fichier attendu | Contenu suggere |
|---|---|
| `colab_training.png` | execution du notebook sur Colab (GPU T4) |
| `mlflow_experiments.png` | liste des runs de l'experience ABSA-DistilBERT |
| `mlflow_runs_compare.png` | comparaison des courbes d'apprentissage |
| `mlflow_registry.png` | registre de modeles et stades Production |
| `producer_logs.png` | journal du producer (batches envoyes) |
| `consumer_logs.png` | journal du consumer (analyse + tickets) |
| `swagger_absa.png` | page /docs de l'API FastAPI |
| `prometheus_targets.png` | page Targets de Prometheus |
| `docker_ps.png` | sortie de `docker compose ps` |

## Structure

```
main.tex          document maitre
preambule.tex     mise en page, styles, macro \figimg
chapitres/        couverture, liminaires, 11 chapitres, conclusion, bibliographie
```

## Chiffres du rapport

Toutes les metriques citees proviennent de la base MLflow du projet
(`ml/mlflow/store/mlflow.db`) et des relevés Prometheus de la session de
validation. Elles ne sont pas inventees.
