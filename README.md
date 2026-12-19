# Beyond the Diagnosis: METABRIC Breast Cancer Survival & Treatment Analytics

## Why this dashboard is useful

This dashboard makes a large breast cancer research dataset easier to explore and understand. Students, educators, researchers, and other interested readers can use it to examine who is represented in the METABRIC study, how recorded outcomes vary across patient groups, and what treatment and surgery patterns appear in the data.

Interactive filters let you focus on a cohort and see the related charts and summaries update together. Kaplan-Meier plots introduce a more appropriate way to explore time-to-event outcomes than treating a simple alive/deceased count as a survival rate. Data-quality summaries and methodology notes explain how the source data are handled, while the aggregate CSV export supports further analysis without exposing patient-level rows or identifiers.

The results describe the study cohort only. They are not population-wide breast cancer incidence estimates, personalized medical advice, proof of treatment effectiveness, or evidence that one surgery is safer than another.

## What you can explore

The dashboard is organized around three questions:

1. **Who is represented?** Explore age, tumour characteristics, and recorded status.
2. **How do recorded outcomes vary?** Compare recorded outcomes and Kaplan-Meier survival estimates across selected groups.
3. **What treatment patterns appear?** Examine recorded surgery and treatment distributions.

The **Data Quality & Methodology** tab provides validation summaries, definitions, interpretation limits, source attribution, and an aggregate summary table with a CSV download.

## Data source

The application retrieves the de-identified METABRIC patient and sample clinical files from cBioPortal DataHub over HTTPS when it runs. An internet connection is required to load the data; no local CSV or fabricated fallback dataset is used.

- [METABRIC study on cBioPortal](https://www.cbioportal.org/study/summary?id=brca_metabric)
- [METABRIC files in cBioPortal DataHub](https://github.com/cBioPortal/datahub/tree/master/public/brca_metabric)

The dashboard lists original-study references and additional methodology details in the application.

## Run the dashboard

You need Git, Python (Python 3.11 or newer recommended), and an internet connection.

### Windows (PowerShell)

```powershell
git clone https://github.com/Pragati5555-phoenix/Breast-Cancer-Survival-Treatment-Analytics.git
cd Breast-Cancer-Survival-Treatment-Analytics
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

If PowerShell prevents environment activation, you can run the app with the virtual environment's Python directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

### macOS or Linux

```bash
git clone https://github.com/Pragati5555-phoenix/Breast-Cancer-Survival-Treatment-Analytics.git
cd Breast-Cancer-Survival-Treatment-Analytics
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Streamlit prints a local address in the terminal, usually `http://localhost:8501`. Open that address in your browser. The first uncached launch downloads and validates the source data, so it may take a little time. If data retrieval fails, check your internet connection and use **Retry Data Load**; the dashboard does not substitute sample or synthetic data.

## Use the dashboard effectively

1. **Wait for data loading and validation.** Read any status or warning messages before interpreting results.
2. **Set the cohort in the sidebar.** Adjust the age-at-diagnosis range and select observed categories for tumour stage, surgery, treatment status, or recorded survival status. The available categories come from the source data. Use **Reset Filters** to restore the full cohort. If no patients match a combination, broaden or reset the filters.
3. **Start with the three analysis tabs.** Review the cohort overview, recorded outcome comparisons, and treatment patterns. All applicable charts and KPIs update for the selected cohort.
4. **Explore charts.** Hover over Plotly charts for values and group sizes; use their interactive controls to inspect the displayed data.
5. **Interpret survival plots carefully.** Kaplan-Meier estimates use the documented survival duration and event status. Censored patients are not guaranteed to survive later, and observational group differences do not establish causation.
6. **Check definitions and data quality.** Open the expanders in **Data Quality & Methodology** to review missingness, exclusions, denominators, source details, and analytical limitations.
7. **Download aggregate results if needed.** In **Aggregated Data Table & CSV Download**, choose a supported grouping and download the summary. The export reflects the active filters and contains grouped statistics, not patient-level records.

## Important limitations

- The METABRIC cohort is a research study, not a representative sample of the general population; its distributions do not measure population incidence.
- A recorded alive/deceased count is not a five-year survival rate. Survival estimates depend on valid follow-up time, event definitions, and censoring.
- Treatment and surgery comparisons are observational and may reflect differences in patient or tumour characteristics. They do not prove treatment effectiveness or surgical safety.
- The dashboard is for educational and aggregate research exploration only. It does not provide personalized medical advice or individual predictions.
