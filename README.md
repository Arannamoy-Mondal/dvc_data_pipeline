# dvc_demo_data_pipeline

# dagshub link: https://dagshub.com/darwald2024/dvc_demo_data_pipeline

# ML Pipeline
- Preprocessing -> Training -> Evaluation

# dvc stage 1 --> stage 2 --> stage 3


# Preprocess pipeline:
```bash
dvc stage add -n preprocess \
-p preprocess.input,preprocess.output \
-d src/preprocess.py -d data/raw/data.csv \
-o data/processed/data.csv \
python src/preprocess.py
```

`Flags:`

`-n: create new stage`

`-p: tracks stages`

`-d: dependency for the stage`

`-o: output of the stage`


# Training pipeline:

```bash
dvc stage add -n train \
-p train.data,train.model,train.random_state,train.n_estimators,train.max_depth \
-d src/train.py -d data/raw/data.csv \
-o  model/model.pkl \
python src/train.py
```

# Evaluation stage:

```bash
dvc stage add -n evaluate -d src/evaluate.py -d model/model.pkl -d data/raw/data.csv python src/evaluate.py
```



# For runing the pipeline

```bash
dvc repro
```

#

```bash
dvc pull -r origin
dvc push -r origin
```