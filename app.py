import os
import re
import sqlite3
import tempfile

import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

from groq import Groq

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI SQL Data Analyst",
    page_icon="🧠",
    layout="wide",
)

st.title("🧠 AI SQL Data Analyst Agent")
st.caption("Upload a CSV → ask questions in plain English → get answers, SQL queries & charts")

# ── Session state ─────────────────────────────────────────────────────────────
for key, default in {
    "messages": [],
    "db_path": None,
    "df": None,
    "table_name": None,
    "processed_file": None,
    "schema_str": None,
    "groq_client": None,
    "model_choice": "llama-3.1-8b-instant",
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


# ── Helper: build compact schema string ───────────────────────────────────────
def build_schema(df: pd.DataFrame, table_name: str) -> str:
    cols = []
    for col in df.columns:
        dtype = df[col].dtype
        if pd.api.types.is_integer_dtype(dtype):
            sql_type = "INTEGER"
        elif pd.api.types.is_float_dtype(dtype):
            sql_type = "REAL"
        else:
            sql_type = "TEXT"
        cols.append(f"  {col} {sql_type}")
    return f"Table: {table_name}\nColumns:\n" + "\n".join(cols)


# ── Helper: handle metadata questions directly (no LLM needed) ────────────────
def handle_metadata_question(question: str, df: pd.DataFrame) -> str | None:
    """
    Returns a direct answer string for questions about schema/structure,
    or None if the question should be passed to the SQL pipeline.
    """
    q = question.lower().strip()

    # Column count
    if any(p in q for p in ["how many columns", "number of columns", "count of columns", "total columns"]):
        col_list = ", ".join(df.columns.tolist())
        return f"There are **{len(df.columns)} columns** in the dataset:\n\n`{col_list}`"

    # Row count
    if any(p in q for p in ["how many rows", "number of rows", "count of rows", "total rows", "how many records", "how many entries"]):
        return f"There are **{len(df):,} rows** in the dataset."

    # Column names / list columns
    if any(p in q for p in ["what are the columns", "list the columns", "show columns", "column names", "what columns", "which columns"]):
        col_list = "\n".join(f"- `{c}`" for c in df.columns)
        return f"The dataset has {len(df.columns)} columns:\n\n{col_list}"

    # Dataset shape / size / dimensions
    if any(p in q for p in ["shape of", "size of", "dimensions of", "what is the shape", "dataset size"]):
        return f"The dataset has **{len(df):,} rows** and **{len(df.columns)} columns**."

    return None  # Not a metadata question → use SQL pipeline


# ── Helper: ask Groq to generate SQL ─────────────────────────────────────────
def generate_sql(client: Groq, model: str, schema: str, question: str) -> str:
    system_prompt = f"""You are a SQLite SQL expert. Given a table schema, write a single valid SQLite SELECT query to answer the user's question.
Rules:
- Return ONLY the raw SQL query, no markdown, no explanation, no backticks.
- Use only columns that exist in the schema.
- Keep the query simple and efficient.

{schema}"""

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ],
        max_tokens=300,
        temperature=0,
    )
    sql = response.choices[0].message.content.strip()
    # Strip accidental markdown fences
    sql = re.sub(r"```sql|```", "", sql).strip()
    return sql


# ── Helper: ask Groq to explain result ───────────────────────────────────────
def explain_result(client: Groq, model: str, question: str, sql: str, result_str: str) -> str:
    system_prompt = "You are a data analyst. Given a question, the SQL query used, and the query result, write a clear concise answer in 1-3 sentences. No markdown, plain English only."

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Question: {question}\nSQL: {sql}\nResult: {result_str}"},
        ],
        max_tokens=200,
        temperature=0.2,
    )
    return response.choices[0].message.content.strip()


# ── Helper: auto chart ────────────────────────────────────────────────────────
def make_chart(result_df: pd.DataFrame, question: str):
    if len(result_df) == 0 or len(result_df.columns) < 2:
        return None

    num_cols = result_df.select_dtypes(include="number").columns.tolist()
    cat_cols = result_df.select_dtypes(exclude="number").columns.tolist()

    fig, ax = plt.subplots(figsize=(8, 4))
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#1a1f2e")

    if cat_cols and num_cols:
        x_col, y_col = cat_cols[0], num_cols[0]
        plot_df = result_df[[x_col, y_col]].head(15)
        bars = ax.barh(plot_df[x_col].astype(str), plot_df[y_col], color="#4f9cf9", edgecolor="#2563eb")
        ax.set_xlabel(y_col, color="white")
        ax.set_ylabel(x_col, color="white")
    elif len(num_cols) >= 2:
        ax.scatter(result_df[num_cols[0]], result_df[num_cols[1]], color="#4f9cf9", alpha=0.7)
        ax.set_xlabel(num_cols[0], color="white")
        ax.set_ylabel(num_cols[1], color="white")
    else:
        plt.close(fig)
        return None

    ax.set_title(question[:55], color="white", fontsize=10)
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#2d3748")
    plt.tight_layout()
    return fig


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Configuration")
    groq_api_key = st.text_input(
        "Groq API Key",
        type="password",
        placeholder="gsk_...",
        help="Get your free key at console.groq.com",
    )

    model_choice = st.selectbox(
        "LLM Model",
        ["llama-3.1-8b-instant", "llama3-70b-8192", "mixtral-8x7b-32768"],
        help="Larger models = better SQL but slower",
    )

    st.divider()
    st.header("📂 Upload CSV")
    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])

    process_btn = st.button("🔄 Process CSV", type="primary")

    if process_btn:
        if not groq_api_key:
            st.error("Please enter your Groq API key first.")
        elif not uploaded_file:
            st.error("Please upload a CSV file.")
        else:
            with st.spinner("Reading CSV..."):
                df = pd.read_csv(uploaded_file)
                df.columns = [
                    col.strip().lower().replace(" ", "_").replace("-", "_").replace(".", "_")
                    for col in df.columns
                ]
                st.session_state.df = df

            with st.spinner("Loading into SQLite..."):
                tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
                db_path = tmp.name
                tmp.close()

                table_name = os.path.splitext(uploaded_file.name)[0]
                table_name = "".join(c if c.isalnum() else "_" for c in table_name).lower()
                if table_name[0].isdigit():
                    table_name = "data_" + table_name

                conn = sqlite3.connect(db_path)
                df.to_sql(table_name, conn, if_exists="replace", index=False)
                conn.close()

                st.session_state.db_path = db_path
                st.session_state.table_name = table_name
                st.session_state.schema_str = build_schema(df, table_name)

            with st.spinner("Setting up AI..."):
                st.session_state.groq_client = Groq(api_key=groq_api_key)
                st.session_state.model_choice = model_choice
                st.session_state.processed_file = uploaded_file.name
                st.session_state.messages = []

            st.success(f"✅ Ready! `{table_name}` loaded with {len(df)} rows & {len(df.columns)} columns.")

    if st.session_state.processed_file:
        st.divider()
        st.markdown(f"**Loaded:** 📄 `{st.session_state.processed_file}`")
        if st.session_state.df is not None:
            df = st.session_state.df
            st.markdown(f"**Rows:** {len(df)} | **Columns:** {len(df.columns)}")

        st.divider()
        if st.button("🗑️ Clear Chat"):
            st.session_state.messages = []
            st.rerun()

# ── Main area ─────────────────────────────────────────────────────────────────
if st.session_state.groq_client is None:
    st.info("👈 Add your Groq API key, upload a CSV, and click **Process CSV** to get started.")
    st.markdown("### 💡 Example questions you can ask:")
    for ex in [
        "How many rows are in the dataset?",
        "What are the top 5 products by total sales?",
        "What is the average unit price?",
        "Which region has the highest total sales?",
        "How many orders are in each status category?",
    ]:
        st.markdown(f"- *{ex}*")

else:
    # Data preview
    with st.expander("📊 Data Preview", expanded=False):
        st.dataframe(st.session_state.df.head(10), use_container_width=True)
        st.caption(f"Table: `{st.session_state.table_name}` | Columns: {', '.join(st.session_state.df.columns.tolist())}")

    # Render previous messages
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant":
                st.markdown(msg["answer"])
                if msg.get("sql"):
                    with st.expander("🔍 SQL Query Used"):
                        st.code(msg["sql"], language="sql")
                elif msg.get("meta"):
                    st.info("ℹ️ Answered from dataset metadata — no SQL needed.")
                if msg.get("fig"):
                    st.pyplot(msg["fig"])
            else:
                st.markdown(msg["content"])

    # New question
    if question := st.chat_input("Ask a question about your data..."):
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    client = st.session_state.groq_client
                    model = st.session_state.model_choice
                    df = st.session_state.df

                    # ── Fast path: metadata questions answered directly ────────
                    meta_answer = handle_metadata_question(question, df)
                    if meta_answer:
                        st.markdown(meta_answer)
                        st.info("ℹ️ Answered directly from dataset metadata — no SQL needed.")
                        st.session_state.messages.append({
                            "role": "assistant",
                            "answer": meta_answer,
                            "sql": None,
                            "fig": None,
                            "meta": True,
                        })

                    else:
                        # ── SQL pipeline ──────────────────────────────────────
                        # Step 1: Generate SQL
                        sql = generate_sql(client, model, st.session_state.schema_str, question)

                        # Step 2: Execute SQL
                        conn = sqlite3.connect(st.session_state.db_path)
                        try:
                            result_df = pd.read_sql_query(sql, conn)
                        except Exception as sql_err:
                            conn.close()
                            raise ValueError(f"SQL execution failed: {sql_err}\nGenerated SQL: {sql}")
                        conn.close()

                        # Step 3: Explain result
                        result_str = result_df.to_string(index=False) if len(result_df) <= 20 else result_df.head(20).to_string(index=False) + f"\n... ({len(result_df)} rows total)"
                        answer = explain_result(client, model, question, sql, result_str)

                        st.markdown(answer)

                        with st.expander("🔍 SQL Query Used"):
                            st.code(sql, language="sql")

                        # Step 4: Chart if applicable
                        chart_keywords = ["top", "most", "least", "highest", "lowest", "count", "average",
                                          "sum", "distribution", "compare", "show", "chart", "plot", "visualize",
                                          "graph", "per", "by", "each", "breakdown"]
                        fig = None
                        if any(k in question.lower() for k in chart_keywords) and len(result_df.columns) >= 2:
                            fig = make_chart(result_df, question)
                            if fig:
                                st.pyplot(fig)

                        st.session_state.messages.append({
                            "role": "assistant",
                            "answer": answer,
                            "sql": sql,
                            "fig": fig,
                        })

                except Exception as e:
                    err_msg = f"⚠️ {str(e)}"
                    st.error(err_msg)
                    st.session_state.messages.append({
                        "role": "assistant",
                        "answer": err_msg,
                        "sql": None,
                        "fig": None,
                    })