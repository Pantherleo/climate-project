# Notebook catalogue

This catalogue inventories the notebooks currently present. Cell counts and imports are static observations, not evidence of successful execution. Filenames are retained for traceability. See `file_migration.csv` for original locations.

| Notebook | Cells | Main model/tool imports |
| --- | ---: | --- |
| [imd.ipynb](../notebooks/00_collection/imd.ipynb) | 2 | requests |
| [web_scr.ipynb](../notebooks/00_collection/web_scr.ipynb) | 1 | No remaining model imports |
| [aligarh_civil_preprocessing.ipynb](../notebooks/01_preprocessing/aligarh_civil_preprocessing.ipynb) | 47 | sklearn, statsmodels, tensorflow, xgboost |
| [preprocessing1.ipynb](../notebooks/01_preprocessing/preprocessing1.ipynb) | 5 | sklearn, tensorflow, xgboost |
| [aqi_stationary.ipynb](../notebooks/02_forecasting/aqi_stationary.ipynb) | 18 | prophet, sklearn, statsmodels, tensorflow |
| [bilst_ahad.ipynb](../notebooks/02_forecasting/bilst_ahad.ipynb) | 12 | bayes_opt, sklearn, streamlit, tensorflow |
| [fubk.ipynb](../notebooks/02_forecasting/fubk.ipynb) | 3 | sklearn, tensorflow |
| [lstm+all.ipynb](../notebooks/02_forecasting/lstm+all.ipynb) | 1 | sklearn, statsmodels, tensorflow, xgboost |
| [lstm_a.ipynb](../notebooks/02_forecasting/lstm_a.ipynb) | 8 | No remaining model imports |
| [prophet_aqi_ahad.ipynb](../notebooks/02_forecasting/prophet_aqi_ahad.ipynb) | 1 | prophet, sklearn |
| [Sarima.ipynb](../notebooks/02_forecasting/Sarima.ipynb) | 1 | sklearn, statsmodels, xgboost |
| [xg_winters_ahad.ipynb](../notebooks/02_forecasting/xg_winters_ahad.ipynb) | 5 | sklearn, statsmodels, xgboost |
| [xgboost_lstm.ipynb](../notebooks/02_forecasting/xgboost_lstm.ipynb) | 1 | sklearn, tensorflow, xgboost |
| [gradio.ipynb](../notebooks/03_demos/gradio.ipynb) | 1 | gradio, sklearn |
| [scrapper.ipynb](../notebooks/03_demos/scrapper.ipynb) | 5 | fastapi, requests, sklearn, streamlit, tensorflow, xgboost |
| [streamlit.ipynb](../notebooks/03_demos/streamlit.ipynb) | 2 | prophet, streamlit |
| [streamlitt.ipynb](../notebooks/03_demos/streamlitt.ipynb) | 1 | prophet, streamlit |
| [comparison.ipynb](../notebooks/04_exploratory/comparison.ipynb) | 39 | gradio, prophet, sklearn, skopt, statsmodels, tensorflow, xgboost |
| [sec.ipynb](../notebooks/04_exploratory/sec.ipynb) | 36 | sklearn, tensorflow |
| [test1.ipynb](../notebooks/04_exploratory/test1.ipynb) | 22 | sklearn, statsmodels, tensorflow, xgboost |
| [Untitled-1.ipynb](../notebooks/04_exploratory/Untitled-1.ipynb) | 55 | sklearn |

`python_scripts/xh_winters_gulam.py` was originally named `.ipynb` but contained plain Python. It is listed with scripts rather than notebooks.

Historical notebooks may contain outputs after the earlier error-cell cleanup even where their defining code is now absent. See the reproduction guide before running them.
