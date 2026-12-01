import io
from math import gamma, sqrt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy import stats
import streamlit as st

st.set_page_config(page_title="Universal Cpk & Ppk Generator", layout="wide")
st.title("Universal Cpk & Ppk Generator")
st.caption(
    "All Common Cpk Within-σ Methods + Ppk • Single-Column, Matrix & Transposed Excel/CSV • "
    "One-Sided & Two-Sided Specs • ±3σ • Min/Max • Gaussian Fit"
)

D2_TWO = 1.128

D2_TABLE = {
    2: 1.128, 3: 1.693, 4: 2.059, 5: 2.326, 6: 2.534, 7: 2.704, 8: 2.847, 9: 2.970, 10: 3.078,
    11: 3.173, 12: 3.258, 13: 3.336, 14: 3.407, 15: 3.472, 16: 3.532, 17: 3.588, 18: 3.640, 19: 3.689, 20: 3.735,
    21: 3.778, 22: 3.819, 23: 3.858, 24: 3.895, 25: 3.931,
}


def c4_factor(n: int) -> float:
    if n < 2:
        return np.nan
    return sqrt(2.0 / (n - 1)) * gamma(n / 2.0) / gamma((n - 1) / 2.0)


def d2_factor(n: int) -> float:
    if n < 2:
        return np.nan
    if n in D2_TABLE:
        return D2_TABLE[n]
    return float(stats.norm.ppf((n - 0.375) / (n + 0.25)) * 2.0 * sqrt(1.0 - (1.0 / (n ** 2))))


def clean_numeric_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce").astype(float)
    cleaned_str = (
        series.astype(str)
        .str.strip()
        .str.replace(",", "", regex=False)
        .replace({"": np.nan, "nan": np.nan, "None": np.nan, "NA": np.nan, "N/A": np.nan, "-": np.nan})
    )
    return pd.to_numeric(cleaned_str, errors="coerce").astype(float)


def read_table(file, sheet, header_row: int, transpose: bool) -> pd.DataFrame:
    name = file.name.lower()
    if name.endswith(".csv"):
        df = pd.read_csv(file, header=header_row)
    else:
        df = pd.read_excel(file, sheet_name=sheet, header=header_row)

    df = df.dropna(how="all").dropna(axis=1, how="all").reset_index(drop=True)

    if transpose and not df.empty:
        first_col = df.iloc[:, 0].astype(str)
        df = df.iloc[:, 1:].transpose()
        df.columns = [
            f"{lbl}_{i}" if pd.isna(lbl) or str(lbl).strip() == "" else str(lbl).strip()
            for i, lbl in enumerate(first_col)
        ]
        df = df.reset_index(drop=True)

    cols = []
    seen = {}
    for i, c in enumerate(df.columns):
        base = str(c).strip() if str(c).strip() else f"Col_{i+1}"
        if base in seen:
            seen[base] += 1
            cols.append(f"{base}_{seen[base]}")
        else:
            seen[base] = 0
            cols.append(base)
    df.columns = cols
    return df


def compute_moving_range_sigma(arr: np.ndarray, fallback_sd: float):
    if len(arr) >= 2:
        mr_bar = float(np.mean(np.abs(np.diff(arr))))
        if mr_bar > 0:
            return mr_bar / D2_TWO, "Pooled Flattened MR/d₂"
    return fallback_sd, "Overall s (fallback)"


def compute_row_subgroup_sigma(num_df: pd.DataFrame, mode: str, fallback_sd: float):
    stds = []
    ranges = []
    sizes = []

    for _, row in num_df.iterrows():
        arr = row.to_numpy(dtype=float)
        arr = arr[~np.isnan(arr)]
        k = len(arr)
        if k >= 2:
            stds.append(float(np.std(arr, ddof=1)))
            ranges.append(float(np.max(arr) - np.min(arr)))
            sizes.append(k)

    if not sizes:
        return fallback_sd, "Overall s (fallback)"

    avg_n = max(2, int(round(float(np.mean(sizes)))))

    if mode == "sbar_c4":
        c4_val = c4_factor(avg_n)
        s_bar = float(np.mean(stds))
        if c4_val and not np.isnan(c4_val) and c4_val > 0 and s_bar > 0:
            return s_bar / c4_val, f"Row Subgroup s̄/c₄ (avg n={avg_n})"
    elif mode == "rbar_d2":
        d2_val = d2_factor(avg_n)
        r_bar = float(np.mean(ranges))
        if d2_val and not np.isnan(d2_val) and d2_val > 0 and r_bar > 0:
            return r_bar / d2_val, f"Row Subgroup R̄/d₂ (avg n={avg_n})"
    elif mode == "rms_s":
        rms = float(np.sqrt(np.mean(np.square(stds))))
        if rms > 0:
            return rms, f"Pooled Row RMS s (avg n={avg_n})"

    return fallback_sd, "Overall s (fallback)"


def compute_colwise_mr_sigma(num_df: pd.DataFrame, fallback_sd: float):
    col_sigs = []
    for c in num_df.columns:
        arr = num_df[c].to_numpy(dtype=float)
        arr = arr[~np.isnan(arr)]
        if len(arr) >= 2:
            mr_bar = float(np.mean(np.abs(np.diff(arr))))
            if mr_bar > 0:
                col_sigs.append(mr_bar / D2_TWO)
    if col_sigs:
        return float(np.mean(col_sigs)), f"Column-wise MR̄/d₂ ({len(col_sigs)} cols)"
    return fallback_sd, "Overall s (fallback)"


def compute_column_subgroup_sigma(df: pd.DataFrame, col: str, sub_col: str, fallback_sd: float):
    sub = pd.DataFrame({
        "grp": df[sub_col],
        "val": clean_numeric_series(df[col]),
    }).dropna()

    num, den = 0.0, 0
    for _, grp in sub.groupby("grp", sort=False):
        arr = grp["val"].to_numpy(dtype=float)
        if len(arr) >= 2:
            num += (len(arr) - 1) * float(np.var(arr, ddof=1))
            den += len(arr) - 1

    if den > 0 and num > 0:
        return float(np.sqrt(num / den)), f"Subgroup σ ({sub_col})"

    return fallback_sd, "Overall s (fallback)"


def resolve_within_sigma(
    sigma_choice: str,
    values: np.ndarray,
    fallback_sd: float,
    num_matrix: pd.DataFrame | None = None,
    df: pd.DataFrame | None = None,
    col: str | None = None,
    sub_col: str | None = None,
):
    clean = values[~np.isnan(values)]

    if sigma_choice == "Overall s":
        return fallback_sd, "Overall s"

    if sigma_choice == "Pooled Flattened MR/d₂":
        return compute_moving_range_sigma(clean, fallback_sd)

    if sigma_choice == "Row Subgroup s̄/c₄":
        if num_matrix is not None and not num_matrix.empty:
            return compute_row_subgroup_sigma(num_matrix, "sbar_c4", fallback_sd)
        return compute_moving_range_sigma(clean, fallback_sd)

    if sigma_choice == "Row Subgroup R̄/d₂":
        if num_matrix is not None and not num_matrix.empty:
            return compute_row_subgroup_sigma(num_matrix, "rbar_d2", fallback_sd)
        return compute_moving_range_sigma(clean, fallback_sd)

    if sigma_choice == "Pooled Row RMS s":
        if num_matrix is not None and not num_matrix.empty:
            return compute_row_subgroup_sigma(num_matrix, "rms_s", fallback_sd)
        return compute_moving_range_sigma(clean, fallback_sd)

    if sigma_choice == "Column-wise MR̄/d₂":
        if num_matrix is not None and not num_matrix.empty:
            return compute_colwise_mr_sigma(num_matrix, fallback_sd)
        return compute_moving_range_sigma(clean, fallback_sd)

    if sigma_choice == "Subgroup Column (Pooled Within)":
        if sub_col and df is not None and col and col in df.columns and sub_col in df.columns:
            return compute_column_subgroup_sigma(df, col, sub_col, fallback_sd)
        return compute_moving_range_sigma(clean, fallback_sd)

    # Auto (Recommended)
    if sub_col and df is not None and col and col in df.columns and sub_col in df.columns:
        return compute_column_subgroup_sigma(df, col, sub_col, fallback_sd)
    if num_matrix is not None and not num_matrix.empty and len(num_matrix.columns) >= 2:
        return compute_row_subgroup_sigma(num_matrix, "sbar_c4", fallback_sd)
    return compute_moving_range_sigma(clean, fallback_sd)


def indices(mean: float, sig: float, lsl: float | None, usl: float | None):
    if sig is None or np.isnan(sig) or sig <= 0:
        return np.nan, np.nan, np.nan, np.nan

    low = (mean - lsl) / (3.0 * sig) if lsl is not None else np.nan
    high = (usl - mean) / (3.0 * sig) if usl is not None else np.nan

    if lsl is not None and usl is not None:
        pot = (usl - lsl) / (6.0 * sig)
        act = float(np.nanmin([low, high]))
    elif lsl is not None:
        pot, act = np.nan, low
    elif usl is not None:
        pot, act = np.nan, high
    else:
        pot, act = np.nan, np.nan

    return pot, act, low, high


def analyze_values(
    values: np.ndarray,
    total_count: int,
    lsl: float | None,
    usl: float | None,
    within_sigma: float,
    within_method: str,
):
    clean = values[~np.isnan(values)]
    if len(clean) < 2:
        raise ValueError("Need at least 2 valid numeric readings.")
    if lsl is None and usl is None:
        raise ValueError("Enter at least one specification limit: LSL or USL.")
    if lsl is not None and usl is not None and usl <= lsl:
        raise ValueError("USL must be greater than LSL when both limits are enabled.")

    mean = float(np.mean(clean))
    sd_all = float(np.std(clean, ddof=1))
    if sd_all == 0:
        raise ValueError("All valid readings are identical (standard deviation is 0).")

    cp, cpk, cpl, cpu = indices(mean, within_sigma, lsl, usl)
    pp, ppk, ppl, ppu = indices(mean, sd_all, lsl, usl)

    p_low = float(stats.norm.cdf((lsl - mean) / sd_all)) if lsl is not None else 0.0
    p_high = float(stats.norm.sf((usl - mean) / sd_all)) if usl is not None else 0.0

    norm_p = np.nan
    if 8 <= len(clean) <= 5000:
        try:
            _, norm_p = stats.shapiro(clean)
            norm_p = float(norm_p)
        except Exception:
            norm_p = np.nan

    return {
        "clean": clean,
        "n": len(clean),
        "skipped": int(max(0, total_count - len(clean))),
        "mean": mean,
        "min": float(np.min(clean)),
        "max": float(np.max(clean)),
        "sd_all": sd_all,
        "sd_in": within_sigma,
        "method": within_method,
        "s3_low": mean - 3.0 * sd_all,
        "s3_high": mean + 3.0 * sd_all,
        "cp": cp,
        "cpk": cpk,
        "cpl": cpl,
        "cpu": cpu,
        "pp": pp,
        "ppk": ppk,
        "ppl": ppl,
        "ppu": ppu,
        "ppm": (p_low + p_high) * 1e6,
        "norm_p": norm_p,
    }


def fmt(v, d=3):
    return "—" if v is None or np.isnan(v) else f"{v:.{d}f}"


def r_or_none(v, d):
    return None if v is None or np.isnan(v) else round(float(v), d)


def build_summary_row(name: str, res: dict, lsl: float | None, tgt: float | None, usl: float | None) -> dict:
    return {
        "Selection": name,
        "n": res["n"],
        "LSL": lsl,
        "Target": tgt,
        "USL": usl,
        "Min": round(res["min"], 6),
        "Max": round(res["max"], 6),
        "Mean": round(res["mean"], 6),
        "Within_Sigma": r_or_none(res["sd_in"], 6),
        "Overall_Sigma": round(res["sd_all"], 6),
        "Within_Method": res["method"],
        "Minus_3Sigma": round(res["s3_low"], 6),
        "Plus_3Sigma": round(res["s3_high"], 6),
        "Cp": r_or_none(res["cp"], 3),
        "Cpk": r_or_none(res["cpk"], 3),
        "CPL": r_or_none(res["cpl"], 3),
        "CPU": r_or_none(res["cpu"], 3),
        "Pp": r_or_none(res["pp"], 3),
        "Ppk": r_or_none(res["ppk"], 3),
        "PPL": r_or_none(res["ppl"], 3),
        "PPU": r_or_none(res["ppu"], 3),
        "Est_PPM": round(res["ppm"], 1),
        "Normal_p": r_or_none(res["norm_p"], 4),
    }


st.session_state.setdefault("lsl", 4.000000)
st.session_state.setdefault("usl", 20.100000)
st.session_state.setdefault("tgt", 13.250000)

with st.sidebar:
    st.header("1. Data File")
    uploaded = st.file_uploader("Upload Excel or CSV", type=["xlsx", "xls", "csv"])
    header_row = st.number_input("Header row (0 = row 1)", min_value=0, max_value=50, value=1)
    transpose_data = st.checkbox("Transpose data (Rows ↔ Columns)", value=False)
    show_preview = st.checkbox("Show data preview", value=False)

    sheet = None
    if uploaded is not None and not uploaded.name.lower().endswith(".csv"):
        try:
            sheets = pd.ExcelFile(uploaded).sheet_names
            sheet = st.selectbox("Sheet", sheets)
        except Exception as e:
            st.error(f"Sheet error: {e}")

    st.header("2. Cpk Within-σ Method")
    sigma_choice = st.selectbox(
        "Choose how Cpk estimates within-σ",
        options=[
            "Auto (Recommended)",
            "Row Subgroup s̄/c₄",
            "Row Subgroup R̄/d₂",
            "Pooled Row RMS s",
            "Pooled Flattened MR/d₂",
            "Column-wise MR̄/d₂",
            "Subgroup Column (Pooled Within)",
            "Overall s",
        ],
        index=0,
    )

    st.header("3. Chart Overlays")
    show_3s = st.checkbox("Show ±3σ", value=True)
    show_gauss = st.checkbox("Show Gaussian curve", value=True)
    show_mm = st.checkbox("Show Min / Max on run chart", value=True)

if uploaded is None:
    st.info("Upload your company Excel (.xlsx / .xls) or CSV file in the sidebar to begin.")
    st.stop()

try:
    df = read_table(uploaded, sheet, int(header_row), transpose_data)
except Exception as e:
    st.error(f"Load error: {e}")
    st.stop()

if df.empty:
    st.warning("No non-empty rows found. Try changing **Header row** or **Transpose**.")
    st.stop()

if show_preview:
    with st.expander("Loaded Table Preview (First 20 Rows)", expanded=True):
        st.dataframe(df.head(20), use_container_width=True)

num_cols = [c for c in df.columns if clean_numeric_series(df[c]).notna().sum() >= 2]
if not num_cols:
    st.error("No columns with at least 2 numeric values found. Adjust **Header row** or **Transpose**.")
    st.dataframe(df.head(15), use_container_width=True)
    st.stop()

col_mode = st.radio(
    "Analysis mode",
    options=[
        "Pool Multiple / All Numeric Columns",
        "Single Column",
        "Batch All Selected Columns",
    ],
    horizontal=True,
)

work = df.copy()
batch_mode = False
num_matrix = None
col = None
sub_col = None

if col_mode == "Single Column":
    c1, c2, c3 = st.columns(3)
    with c1:
        col = st.selectbox("Measurement column", num_cols)
    with c2:
        sub_col = st.selectbox("Subgroup column (for Cpk)", [None] + [c for c in df.columns if c != col])
    with c3:
        f_col = st.selectbox("Filter column", [None] + [c for c in df.columns if c != col])

    if f_col:
        vals_opt = work[f_col].dropna().unique().tolist()
        sel = st.multiselect(f"Filter {f_col}", vals_opt, default=vals_opt)
        if sel:
            work = work[work[f_col].isin(sel)]

    raw_s = clean_numeric_series(work[col])
    values = raw_s.to_numpy(dtype=float)
    total_count = len(raw_s)
    label_name = col

elif col_mode == "Pool Multiple / All Numeric Columns":
    chosen_cols = st.multiselect(
        "Select columns to pool together",
        options=num_cols,
        default=num_cols,
    )
    if not chosen_cols:
        st.warning("Select at least one column.")
        st.stop()

    num_matrix = pd.DataFrame({c: clean_numeric_series(work[c]) for c in chosen_cols})
    pooled = pd.concat([num_matrix[c] for c in chosen_cols], ignore_index=True)
    values = pooled.to_numpy(dtype=float)
    total_count = len(pooled)
    label_name = f"Pooled ({len(chosen_cols)} cols)"

else:
    batch_mode = True
    chosen_cols = st.multiselect(
        "Select columns to evaluate in batch",
        options=num_cols,
        default=num_cols,
    )
    if not chosen_cols:
        st.warning("Select at least one column.")
        st.stop()
    chart_col = st.selectbox("Column for detail charts", options=chosen_cols)
    raw_s = clean_numeric_series(work[chart_col])
    values = raw_s.to_numpy(dtype=float)
    total_count = len(raw_s)
    label_name = chart_col

with st.container(border=True):
    st.subheader("Specification Limits")
    st.caption("For one-sided specs like ≥ 4, keep **Use LSL** checked (4) and uncheck **Use USL**.")
    mode = st.radio("Spec input", ["LSL & USL", "Nominal ± Tolerance"], horizontal=True)
    if mode == "Nominal ± Tolerance":
        n1, n2, n3 = st.columns([2, 2, 1])
        nom = n1.number_input("Nominal", value=float(st.session_state.tgt), format="%.6f")
        tol = n2.number_input("± Tolerance", value=2.000000, min_value=0.0, format="%.6f")
        if n3.button("Set Limits", use_container_width=True):
            st.session_state.tgt = float(nom)
            st.session_state.lsl = float(nom - tol)
            st.session_state.usl = float(nom + tol)
            st.rerun()

    s1, s2, s3 = st.columns(3)
    use_lsl = s1.checkbox("Use LSL", value=True)
    lsl_in = s1.number_input("LSL", value=float(st.session_state.lsl), format="%.6f", disabled=not use_lsl)
    lsl = float(lsl_in) if use_lsl else None
    if use_lsl:
        st.session_state.lsl = lsl

    use_usl = s2.checkbox("Use USL", value=False)
    usl_in = s2.number_input("USL", value=float(st.session_state.usl), format="%.6f", disabled=not use_usl)
    usl = float(usl_in) if use_usl else None
    if use_usl:
        st.session_state.usl = usl

    use_tgt = s3.checkbox("Use Target", value=False)
    tgt_in = s3.number_input("Target", value=float(st.session_state.tgt), format="%.6f", disabled=not use_tgt)
    tgt = float(tgt_in) if use_tgt else None
    if use_tgt:
        st.session_state.tgt = tgt

if batch_mode:
    batch_rows = []
    chart_res = None
    for c_name in chosen_cols:
        c_raw = clean_numeric_series(work[c_name])
        c_vals = c_raw.to_numpy(dtype=float)
        c_clean = c_vals[~np.isnan(c_vals)]
        try:
            fallback_sd = float(np.std(c_clean, ddof=1)) if len(c_clean) >= 2 else np.nan
            w_sig, w_meth = resolve_within_sigma(
                sigma_choice=sigma_choice,
                values=c_vals,
                fallback_sd=fallback_sd,
                df=work,
                col=c_name,
            )
            r_obj = analyze_values(c_vals, len(c_raw), lsl, usl, w_sig, w_meth)
            batch_rows.append(build_summary_row(c_name, r_obj, lsl, tgt, usl))
            if c_name == chart_col:
                chart_res = r_obj
        except Exception as exc:
            batch_rows.append({"Selection": c_name, "Error": str(exc)})

    batch_df = pd.DataFrame(batch_rows)
    st.subheader("Batch Capability Results")
    st.dataframe(batch_df, use_container_width=True, hide_index=True)

    buf = io.StringIO()
    batch_df.to_csv(buf, index=False)
    st.download_button("Download Batch CSV", buf.getvalue(), file_name="batch_cpk_ppk.csv", mime="text/csv")

    if chart_res is None:
        st.stop()
    res = chart_res
else:
    try:
        clean_tmp = values[~np.isnan(values)]
        fallback_sd = float(np.std(clean_tmp, ddof=1)) if len(clean_tmp) >= 2 else np.nan
        w_sig, w_meth = resolve_within_sigma(
            sigma_choice=sigma_choice,
            values=values,
            fallback_sd=fallback_sd,
            num_matrix=num_matrix,
            df=work,
            col=col,
            sub_col=sub_col,
        )
        res = analyze_values(values, total_count, lsl, usl, w_sig, w_meth)
    except Exception as e:
        st.error(str(e))
        st.stop()

    if not np.isnan(res["norm_p"]) and res["norm_p"] < 0.05:
        st.info(
            f"Note: Normality test p = {res['norm_p']:.4f} (< 0.05). "
            "Normal-approximation PPM and Gaussian ±3σ assume an approximate normal distribution."
        )

    st.caption(f"n={res['n']} (skipped={res['skipped']}) • Within σ: {res['method']} • Overall σ={res['sd_all']:.6f}")

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Cp", fmt(res["cp"]))
    k2.metric("Cpk", fmt(res["cpk"]))
    k3.metric("Pp", fmt(res["pp"]))
    k4.metric("Ppk", fmt(res["ppk"]))
    k5.metric("±3σ", f"±{3.0 * res['sd_all']:.5f}")
    k6.metric("Est. PPM", f"{res['ppm']:,.1f}")

    e1, e2, e3, e4 = st.columns(4)
    e1.metric("Min", f"{res['min']:.5f}")
    e2.metric("Max", f"{res['max']:.5f}")
    e3.metric("Mean", f"{res['mean']:.5f}")
    e4.metric("Range", f"{res['max'] - res['min']:.5f}")

    out_df = pd.DataFrame([build_summary_row(label_name, res, lsl, tgt, usl)])
    buf = io.StringIO()
    out_df.to_csv(buf, index=False)
    st.download_button("Download CSV", buf.getvalue(), file_name=f"{label_name}_summary.csv", mime="text/csv")
    st.dataframe(out_df, use_container_width=True, hide_index=True)

clean = res["clean"]
mu, sd = res["mean"], res["sd_all"]
s3_l, s3_h = res["s3_low"], res["s3_high"]

g1, g2 = st.columns(2)
with g1:
    nbins = min(25, max(8, int(np.sqrt(len(clean)))))
    fig_h = go.Figure(go.Histogram(x=clean, nbinsx=nbins, name="Data", opacity=0.65))
    lo = min(res["min"], s3_l, lsl if lsl is not None else np.inf)
    hi = max(res["max"], s3_h, usl if usl is not None else -np.inf)
    pad = 0.08 * (hi - lo) if hi > lo else 0.05
    xg = np.linspace(lo - pad, hi + pad, 300)

    if show_gauss and sd > 0:
        edges = np.histogram_bin_edges(clean, bins=nbins)
        bw = float(np.mean(np.diff(edges))) if len(edges) > 1 else 1.0
        yg = stats.norm.pdf(xg, loc=mu, scale=sd) * len(clean) * bw
        m3 = (xg >= s3_l) & (xg <= s3_h)
        fig_h.add_trace(go.Scatter(x=xg[m3], y=yg[m3], mode="lines", name="±3σ", fill="tozeroy"))
        fig_h.add_trace(go.Scatter(x=xg, y=yg, mode="lines", name="Gaussian", showlegend=False))

    fig_h.add_vline(x=mu, annotation_text="Mean")
    if tgt is not None:
        fig_h.add_vline(x=tgt, line_dash="dot", annotation_text="Target")
    if show_3s:
        fig_h.add_vline(x=s3_l, line_dash="dashdot", annotation_text="-3σ")
        fig_h.add_vline(x=s3_h, line_dash="dashdot", annotation_text="+3σ")
    if lsl is not None:
        fig_h.add_vline(x=lsl, line_dash="dash", line_color="red", annotation_text="LSL")
    if usl is not None:
        fig_h.add_vline(x=usl, line_dash="dash", line_color="red", annotation_text="USL")
    fig_h.update_layout(title="Gaussian Distribution", xaxis_title=label_name, yaxis_title="Count", height=400)
    st.plotly_chart(fig_h, use_container_width=True)

with g2:
    fig_r = go.Figure(go.Scatter(y=clean, mode="lines+markers", name="Readings"))
    fig_r.add_hline(y=mu, annotation_text="Mean")
    if tgt is not None:
        fig_r.add_hline(y=tgt, line_dash="dot", annotation_text="Target")
    if show_3s:
        fig_r.add_hline(y=s3_l, line_dash="dashdot", annotation_text="-3σ")
        fig_r.add_hline(y=s3_h, line_dash="dashdot", annotation_text="+3σ")
    if show_mm:
        fig_r.add_hline(y=res["min"], line_dash="dot", annotation_text="Min")
        fig_r.add_hline(y=res["max"], line_dash="dot", annotation_text="Max")
    if lsl is not None:
        fig_r.add_hline(y=lsl, line_dash="dash", line_color="red", annotation_text="LSL")
    if usl is not None:
        fig_r.add_hline(y=usl, line_dash="dash", line_color="red", annotation_text="USL")
    fig_r.update_layout(title="Run Chart", xaxis_title="Index", yaxis_title=label_name, height=400)
    st.plotly_chart(fig_r, use_container_width=True)
