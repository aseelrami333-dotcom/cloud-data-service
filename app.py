import io
import json

import pandas as pd
import streamlit as st

import jobs
import storage

st.set_page_config(page_title="Cloud Data Service", layout="wide")

# ---------- Sidebar menu ----------
st.sidebar.title("Menu")
page = st.sidebar.radio(
    "Go to",
    ["1. Upload Dataset", "2. Prepare Data", "3. Run Analytics", "4. Job Monitor", "5. Results"],
)

# ---------- Page title ----------
st.title("Cloud-Based Parallel Data Processing Service")

STATUS_ICONS = {"QUEUED": "⏳ QUEUED", "RUNNING": "🔄 RUNNING",
                "COMPLETED": "✅ COMPLETED", "FAILED": "❌ FAILED"}
PREVIEW_ROWS = 1000          # big files: only this many rows are shown in the browser
BIG_FILE_MB = 50             # files bigger than this are not fully loaded in the browser


def read_table(name, file, max_rows=None):
    """Read a CSV / JSON / Parquet file into a pandas table."""
    name = name.lower()
    if name.endswith(".csv"):
        return pd.read_csv(file, nrows=max_rows)
    if name.endswith(".json"):
        data = file.read()
        try:
            df = pd.read_json(io.BytesIO(data))
        except ValueError:
            df = pd.read_json(io.BytesIO(data), lines=True)
        return df.head(max_rows) if max_rows else df
    df = pd.read_parquet(io.BytesIO(file.read()))
    return df.head(max_rows) if max_rows else df


def remember_dataset(df, name, s3_key, preview_only):
    """Keep the dataset in memory so the other pages can use it."""
    if st.session_state.get("s3_key") != s3_key:
        st.session_state.pop("clean_df", None)   # new file -> forget old cleaning
        st.session_state.pop("operations", None)
    st.session_state["df"] = df
    st.session_state["file_name"] = name
    st.session_state["s3_key"] = s3_key
    st.session_state["preview_only"] = preview_only


# =====================================================================
# PAGE 1: Upload
# =====================================================================
if page == "1. Upload Dataset":
    st.header("Upload Dataset")
    st.write("Supported formats: CSV, JSON, Parquet")

    source = st.radio("Where is your dataset?",
                      ["Upload a new file", "Use a file already in cloud storage (S3)"],
                      horizontal=True)

    if source == "Upload a new file":
        uploaded = st.file_uploader("Choose a dataset file", type=["csv", "json", "parquet"])
        if uploaded is not None:
            try:
                df = read_table(uploaded.name, uploaded)
            except Exception as e:
                st.error(f"Could not read the file: {e}")
                st.stop()

            # Save the file in S3 (only once for the same file)
            if st.session_state.get("file_name") != uploaded.name:
                with st.spinner("Saving the file to cloud storage..."):
                    key = storage.upload_dataset(uploaded.name, uploaded.getvalue())
                remember_dataset(df, uploaded.name, key, preview_only=False)
            st.success(f"File '{uploaded.name}' uploaded successfully!")

    else:
        files = storage.list_datasets()
        if not files:
            st.info("There are no files in cloud storage yet.")
            st.stop()

        def label(f):
            name = f["key"].split("/", 1)[1]
            if f["is_folder"]:
                return f"📁 {name}  ({f['files']} files, {f['size_mb']} MB)"
            return f"{name}  ({f['size_mb']} MB)"

        labels = [label(f) for f in files]
        choice = st.selectbox("Choose a dataset from S3", labels)
        chosen = files[labels.index(choice)]
        if st.button("Load this dataset"):
            name = chosen["key"].split("/", 1)[1]
            first = chosen["first_file"]
            big = chosen["is_folder"] or chosen["size_mb"] > BIG_FILE_MB
            try:
                with st.spinner("Reading the data from cloud storage..."):
                    if big and first.lower().endswith(".parquet"):
                        df = storage.preview_parquet(first, PREVIEW_ROWS)
                    else:
                        df = read_table(first, storage.open_dataset(first),
                                        max_rows=PREVIEW_ROWS if big else None)
            except Exception as e:
                st.error(f"Could not read the data: {e}")
                st.stop()
            remember_dataset(df, name, chosen["key"], preview_only=big)

    # ---------- Show information about the current dataset ----------
    if "df" in st.session_state:
        df = st.session_state["df"]
        st.caption(f"Stored in cloud storage: {storage.s3_path(st.session_state['s3_key'])}")
        if st.session_state.get("preview_only"):
            st.warning(f"This is a large dataset. Only the first {PREVIEW_ROWS} rows are shown here. "
                       "The full dataset will be processed by Spark on the cluster.")

        col1, col2 = st.columns(2)
        col1.metric("Rows" + (" (preview)" if st.session_state.get("preview_only") else ""), df.shape[0])
        col2.metric("Columns", df.shape[1])

        st.subheader("Columns")
        info = pd.DataFrame({
            "Column": df.columns,
            "Type": df.dtypes.astype(str).values,
            "Missing values": df.isnull().sum().values,
        })
        st.dataframe(info, use_container_width=True)

        st.subheader("Preview (first 10 rows)")
        st.dataframe(df.head(10), use_container_width=True)

# =====================================================================
# PAGE 2: Prepare
# =====================================================================
elif page == "2. Prepare Data":
    st.header("Prepare Data")

    if "df" not in st.session_state:
        st.warning("Please upload a dataset first (page 1).")
        st.stop()

    df = st.session_state["df"]
    st.write(f"Dataset: **{st.session_state['file_name']}**")

    st.subheader("Before")
    col1, col2, col3 = st.columns(3)
    col1.metric("Rows", len(df))
    col2.metric("Duplicate rows", int(df.duplicated().sum()))
    col3.metric("Missing cells", int(df.isnull().sum().sum()))

    st.subheader("Choose operations")
    remove_dup = st.checkbox("Remove duplicate rows")
    missing_option = st.selectbox(
        "Handle missing values",
        ["Do nothing",
         "Drop rows with missing values",
         "Fill missing values (numbers = mean, text = 'Unknown')"],
    )

    if st.button("Apply operations"):
        clean = df.copy()
        if remove_dup:
            clean = clean.drop_duplicates()
        if missing_option == "Drop rows with missing values":
            clean = clean.dropna()
        elif missing_option.startswith("Fill"):
            num_cols = clean.select_dtypes(include="number").columns
            clean[num_cols] = clean[num_cols].fillna(clean[num_cols].mean())
            clean = clean.fillna("Unknown")

        st.session_state["clean_df"] = clean
        st.session_state["operations"] = {
            "remove_duplicates": remove_dup,
            "missing_values": missing_option,
        }

    if "clean_df" in st.session_state:
        clean = st.session_state["clean_df"]
        st.success("Operations applied!")

        st.subheader("After")
        a, b, c = st.columns(3)
        a.metric("Rows", len(clean), delta=len(clean) - len(df))
        b.metric("Duplicate rows", int(clean.duplicated().sum()))
        c.metric("Missing cells", int(clean.isnull().sum().sum()))

        st.dataframe(clean, use_container_width=True)

        st.download_button(
            "Download prepared data (CSV)",
            clean.to_csv(index=False),
            file_name="prepared_" + st.session_state["file_name"].rsplit(".", 1)[0] + ".csv",
            mime="text/csv",
        )

# =====================================================================
# PAGE 3: Run analytics
# =====================================================================
elif page == "3. Run Analytics":
    st.header("Run Analytics")

    if "df" not in st.session_state:
        st.warning("Please upload a dataset first (page 1).")
        st.stop()

    if "clean_df" in st.session_state:
        data = st.session_state["clean_df"]
        st.info("Using the PREPARED data (from page 2).")
    else:
        data = st.session_state["df"]
        st.info("Using the ORIGINAL data (no preparation applied).")

    columns = list(data.columns)

    analysis = st.selectbox(
        "Choose an analysis",
        ["Classification", "K-Means Clustering",
         "FP-Growth (Association Rules)", "Time-based Aggregation"],
    )

    params = {}
    if analysis == "Classification":
        st.caption("Supervised learning: predict a target column from the other columns.")
        target = st.selectbox("Target column", ["(choose)"] + columns)
        params["target"] = "" if target == "(choose)" else target

    elif analysis == "K-Means Clustering":
        st.caption("Unsupervised learning: group similar rows together.")
        params["k"] = st.slider("Number of clusters (k)", 2, 10, 3)

    elif analysis == "FP-Growth (Association Rules)":
        st.caption("Find items that are often bought together.")
        params["items_column"] = st.selectbox("Items column", columns)
        params["group_column"] = st.selectbox("Group column (e.g. invoice)", columns)
        params["min_support"] = st.slider("Minimum support", 0.01, 0.5, 0.05)

    elif analysis == "Time-based Aggregation":
        st.caption("Summarize a numeric column over time.")
        params["date_column"] = st.selectbox("Date column", columns)
        params["value_column"] = st.selectbox("Value column", columns)
        params["period"] = st.selectbox("Period", ["day", "month"])

    params["operations"] = st.session_state.get("operations", {})
    params["input_s3"] = storage.s3_path(st.session_state["s3_key"])

    if st.button("▶ Run job"):
        job_id = jobs.create_job(st.session_state["file_name"], analysis, params)
        jobs.run_job(job_id, data, analysis, params)
        st.success(f"Job **{job_id}** submitted! Go to **4. Job Monitor** to follow it.")

# =====================================================================
# PAGE 4: Job monitor
# =====================================================================
elif page == "4. Job Monitor":
    st.header("Job Monitor")
    auto = st.toggle("Refresh automatically every 3 seconds", value=True)

    @st.fragment(run_every=3 if auto else None)
    def show_jobs():
        all_jobs = jobs.load_jobs()
        if not all_jobs:
            st.info("No jobs yet. Run one from page 3.")
            return

        rows = []
        for j in reversed(all_jobs):          # newest first
            rows.append({
                "Job ID": j["job_id"],
                "Dataset": j["dataset"],
                "Analysis": j["analysis"],
                "Status": STATUS_ICONS.get(j["status"], j["status"]),
                "Submitted": j["submitted_at"],
                "Started": j["started_at"] or "-",
                "Finished": j["finished_at"] or "-",
                "Duration (s)": j["duration_sec"] if j["duration_sec"] is not None else "-",
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        for j in all_jobs:
            if j["status"] == "FAILED":
                st.error(f"Job {j['job_id']} failed: {j['error']}")

    show_jobs()

# =====================================================================
# PAGE 5: Results
# =====================================================================
elif page == "5. Results":
    st.header("Results")

    done = [j for j in jobs.load_jobs() if j["status"] == "COMPLETED"]
    if not done:
        st.info("No completed jobs yet.")
        st.stop()

    labels = [f"{j['job_id']} | {j['analysis']} | {j['dataset']}" for j in reversed(done)]
    choice = st.selectbox("Choose a completed job", labels)
    job = next(j for j in done if j["job_id"] == choice.split(" | ")[0])

    st.subheader("Job details")
    st.write(f"**Analysis:** {job['analysis']}  |  **Duration:** {job['duration_sec']} s")
    if job.get("result_s3"):
        st.caption(f"Result saved in cloud storage: {job['result_s3']}")
    st.json(job["params"])

    result = job.get("result") or {}
    st.caption(result.get("mode", ""))
    if result.get("workers") is not None:
        st.write(f"**Workers:** {result['workers']}  |  **Spark time:** {result.get('execution_time_sec')} s")

    st.subheader("Data measures")
    m = result.get("measures", {})
    if "rows_before" in m:                      # result from Spark
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Rows before", m["rows_before"])
        c2.metric("Rows after", m["rows_after"])
        c3.metric("Columns", m["columns"])
        c4.metric("Missing values", m["missing_values"])
        c5.metric("Duplicates removed", m["duplicate_rows_removed"])
    elif m:                                     # old result from the local test
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Rows", m.get("rows"))
        c2.metric("Columns", m.get("columns"))
        c3.metric("Missing cells", m.get("missing_cells"))
        c4.metric("Duplicate rows", m.get("duplicate_rows"))

    if result.get("numeric_stats"):
        st.subheader("Numeric columns")
        stats = pd.DataFrame(result["numeric_stats"]).T
        order = [c for c in ["min", "max", "mean"] if c in stats.columns]
        st.dataframe(stats[order], use_container_width=True)

    out = result.get("output")
    if out:
        st.subheader("Analysis result")
        if job["analysis"] == "Classification":
            st.write(f"**Model:** {out.get('model')}  |  **Target:** {out.get('target')}")
            met = out.get("metrics", {})
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Accuracy", f"{met.get('accuracy', 0):.2%}")
            c2.metric("F1 score", f"{met.get('f1', 0):.2%}")
            c3.metric("Precision", f"{met.get('weightedPrecision', 0):.2%}")
            c4.metric("Recall", f"{met.get('weightedRecall', 0):.2%}")
            st.caption(f"Training rows: {met.get('training_rows')}  |  Testing rows: {met.get('testing_rows')}"
                       f"  |  Features: {', '.join(out.get('features', []))}")

        elif job["analysis"] == "K-Means Clustering":
            sil = out.get("silhouette")
            c1, c2 = st.columns(2)
            c1.metric("Clusters (k)", out.get("k"))
            c2.metric("Silhouette", "-" if sil is None else f"{sil:.3f}")
            sizes = pd.DataFrame(list(out.get("cluster_sizes", {}).items()), columns=["Cluster", "Rows"])
            st.bar_chart(sizes, x="Cluster", y="Rows")
            st.caption(f"Features used: {', '.join(out.get('feature_columns', []))}")

        elif job["analysis"] == "FP-Growth (Association Rules)":
            st.metric("Transactions", out.get("transactions_count"))
            items = pd.DataFrame(out.get("frequent_itemsets", []))
            if not items.empty:
                items["items"] = items["items"].apply(", ".join)
                st.write("**Frequent itemsets**")
                st.dataframe(items, use_container_width=True)
            rules = pd.DataFrame(out.get("association_rules", []))
            if not rules.empty:
                rules["antecedent"] = rules["antecedent"].apply(", ".join)
                rules["consequent"] = rules["consequent"].apply(", ".join)
                st.write("**Association rules**")
                st.dataframe(rules, use_container_width=True)
            else:
                st.info("No rules found with confidence 0.8 or more.")

        elif job["analysis"] == "Time-based Aggregation":
            agg = pd.DataFrame(out.get("aggregations", []))
            if not agg.empty:
                st.line_chart(agg, x="period", y="sum")
                st.dataframe(agg, use_container_width=True)

    st.download_button(
        "⬇ Download result (JSON)",
        json.dumps(job, indent=2),
        file_name=f"result_{job['job_id']}.json",
        mime="application/json",
    )
