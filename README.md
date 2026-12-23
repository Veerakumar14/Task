# Titanic Survival Predictor

A small Streamlit app that runs a decision tree trained on the Titanic passenger data.

## Run it
    pip install -r requirements.txt
    streamlit run app.py

## Files
- `train_model.py` trains the model and saves `model.joblib`
- `app.py` is the web app
- `requirements.txt` lists pinned package versions

## Model
Maximum depth 4, `random_state=42`, 80/20 split. Test accuracy 77.1%, slightly below the simple "women survive" rule (77.7%) on the same test set.

Data: [datasciencedojo/datasets](https://github.com/datasciencedojo/datasets)
