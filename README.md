
# Corroded RC Beam Damage Mode Web App

## 1. Files

Place these files in the same folder:

- `app.py`
- `best_rf_model.joblib`
- `requirements.txt`

The supplied model was saved with scikit-learn 1.5.2, so the requirements file pins
`scikit-learn==1.5.2`.

## 2. Recommended Python version

Use Python 3.11.

## 3. Local run

Create a clean environment:

```bash
conda create -n crc_web python=3.11 -y
conda activate crc_web
pip install -r requirements.txt
streamlit run app.py
```

Then open the local address printed by Streamlit, usually:

`http://localhost:8501`

## 4. Streamlit Community Cloud deployment

Upload the three files to a GitHub repository and create a Streamlit app from `app.py`.

A possible final public address can be:

`https://corroded-rc-beam-damage-mode-prediction.streamlit.app/`

Replace the hypothetical URL in your manuscript after deployment.

## 5. Class-label mapping

The supplied model contains labels `0`, `1`, and `2`.
The website currently assumes:

- `0 = F` (Flexural failure)
- `1 = FS` (Flexure-shear failure)
- `2 = S` (Shear failure)

If your original coding differs, edit only the `CLASS_NAME` dictionary near the top of `app.py`.

## 6. Model feature mapping

The model internally expects:

`['ηl', 'ηw', 'h0', 'λ', 'αv', 'αl', 'V1', 's', 'V2']`

These correspond to the paper variables:

- `ηl` -> longitudinal reinforcement corrosion ratio
- `ηw` -> stirrup corrosion ratio
- `h0` -> `h0/b`
- `λ` -> shear-span ratio
- `αv` -> stirrup characteristic parameter
- `αl` -> longitudinal reinforcement characteristic parameter
- `V1` -> `Vstirrup`
- `s` -> `s/h0`
- `V2` -> `Vconcrete`
