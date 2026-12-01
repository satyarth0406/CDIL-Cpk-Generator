# CDIL-Cpk-Generator
A Python application that automates the process of Statistical process control requiring minimal human intervention.
Intended for internal use case in CDIL.
Kindly note the input must me provided in .csv format only as .xlsx format is not supported.
THE APPLICATION IS CAPABLE OF FOLLOWING :-
This Streamlit app generates Cpk and Ppk process-capability reports from uploaded Excel or CSV data.

**Key features**
- Supports Excel sheets and CSV files.
- Handles different table layouts:
  - Single numeric column
  - Pooled multiple columns
  - Batch analysis across selected columns
  - Optional transposed and filtered data
- Configures LSL and USL, including one-sided specifications and nominal/tolerance values.
- Estimates within-process sigma using several methods, including:
  - Subgroup sample/Range statistics
  - Moving range
  - Pooled RMS
  - Pooled within-subgroup sigma
  - Overall standard deviation
- Calculates:
  - **Cp, Cpk, CPL, CPU**
  - **Pp, Ppk, PPL, PPU**
  - Mean, minimum, maximum, range, standard deviations
  - Estimated PPM defect rate
  - Approximate normality test result
- Produces a Gaussian histogram and run chart with configurable overlays for:
  - Mean and target
  - ±3σ limits
  - Specification limits
  - Minimum and maximum
- Displays summary metrics and downloadable CSV result tables.
