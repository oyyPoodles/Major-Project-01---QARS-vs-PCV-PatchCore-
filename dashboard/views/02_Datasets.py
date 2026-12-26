"""Dataset explorer: statistics and previews read from Dataset/ via the project's DatasetRegistry."""

from html import escape

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard import config, state
from dashboard.components import charts, header, metric_cards as mc, research_diagrams, status, tables, theme as T

header.page_header("Datasets", "MVTec AD and MVTec AD 2 as found on disk. Read-only: nothing under Dataset/ is "
                   "modified, moved or copied.")

try:
    table, errors = state.dataset_table()
except Exception as exc:  # noqa: BLE001 - show any indexing problem instead of crashing
    st.markdown(status.notice(f"Could not index the dataset: {escape(str(exc))}", "critical"), unsafe_allow_html=True)
    st.stop()
for e in errors:
    st.markdown(status.notice(escape(e), "warn"), unsafe_allow_html=True)
if table.empty:
    st.markdown(status.notice("No dataset records found. Check <code>configs/dataset.yaml</code> "
                              "(dataset_root) or $QARS_DATASET_ROOT.", "warn"), unsafe_allow_html=True)
    st.stop()

lic = config.benchmark_meta(config.AD1_BENCHMARK).get("license", "see Dataset/license.txt")
st.markdown(status.notice(
    f"<b>License.</b> MVTec AD and MVTec AD 2 are distributed under <b>{escape(lic)}</b> "
    "(attribution, <b>non-commercial</b>, share-alike). Previews here are for research inspection only.",
    "info"), unsafe_allow_html=True)

header.section("From dataset to reported result", "How images become metrics, and which splits are never scored")
research_diagrams.dataset_pipeline()

BENCH_LABEL = {config.AD1_BENCHMARK: "MVTec AD", config.AD2_BENCHMARK: "MVTec AD 2"}
tab_names = [BENCH_LABEL.get(b, b) for b in table["benchmark"].unique()]
tabs = st.tabs(tab_names)

for tab, bench in zip(tabs, table["benchmark"].unique()):
    with tab:
        t = table[table["benchmark"] == bench]
        meta = config.benchmark_meta(bench)
        if meta.get("citation"):
            st.caption(meta["citation"])
        if bench == config.AD2_BENCHMARK:
            st.markdown(status.notice(
                "<b>Private test data.</b> <code>test_private</code> and <code>test_private_mixed</code> have no "
                "labels or masks locally (mask status <i>withheld</i>). They are shown as <b>unlabeled</b>, are "
                "never treated as normal, and are excluded from every evaluation metric. Local metrics use "
                "<code>test_public</code> only; thresholds come from <code>validation</code>.", "warn"),
                unsafe_allow_html=True)
            official = meta.get("official_categories") or []
            missing = [c for c in official if c not in meta.get("categories", [])]
            if missing:
                st.caption(f"Present locally: {', '.join(meta.get('categories', []))}. "
                           f"Official categories not present: {', '.join(missing)}.")

        per_cat = t.groupby("category").agg(
            images=("n_images", "sum"), normal=("n_normal", "sum"), defective=("n_defective", "sum"),
            unlabeled=("n_unlabeled", "sum"), masks=("masks_present", "sum"),
            masks_missing=("masks_missing", "sum")).reset_index()
        train = t[t["split"] == "train"].set_index("category")["n_images"]
        per_cat["train"] = per_cat["category"].map(train).fillna(0).astype(int)
        defects = t.groupby("category")["defect_types"].apply(
            lambda s: sorted({d.strip() for v in s for d in str(v).split(",") if d.strip() not in ("", "-")}))
        per_cat["defect_types"] = per_cat["category"].map(lambda c: len(defects.get(c, [])))

        mc.cards([
            ("Categories", f"{len(per_cat)}", "present on disk"),
            ("Images", f"{int(per_cat['images'].sum()):,}", "all splits", True),
            ("Normal (labelled)", f"{int(per_cat['normal'].sum()):,}", "train + validation + test"),
            ("Defective (labelled)", f"{int(per_cat['defective'].sum()):,}", "test splits with labels"),
            ("Unlabeled (withheld)", f"{int(per_cat['unlabeled'].sum()):,}", "excluded from evaluation"),
        ])

        header.section("Category summary", "All splits; 'unlabeled' = private test images without ground truth")
        tables.show(per_cat[["category", "train", "images", "normal", "defective", "unlabeled",
                             "defect_types", "masks", "masks_missing"]])

        long = per_cat.melt(id_vars="category", value_vars=["normal", "defective", "unlabeled"],
                            var_name="label", value_name="count")
        fig = go.Figure()
        styles = {"normal": (T.SERIES[1], T.SURFACE, ""), "defective": (T.DARK, T.SURFACE, ""),
                  "unlabeled": (T.SURFACE, T.TEXT_3, "/")}
        for lab in ["normal", "defective", "unlabeled"]:
            d = long[long["label"] == lab]
            if d["count"].sum() == 0:
                continue
            fill, edge, hatch = styles[lab]
            fig.add_bar(x=d["count"], y=d["category"], orientation="h", name=lab,
                        marker=dict(color=fill, line=dict(color=edge, width=1),
                                    pattern=dict(shape=hatch, fgcolor=T.TEXT_3, size=5, fillmode="overlay")),
                        hovertemplate=f"<b>%{{y}}</b><br>{lab}: %{{x:,}}<extra></extra>")
        fig.update_layout(template=charts.TEMPLATE, barmode="stack", title="Images per category by label",
                          height=max(260, 30 * len(per_cat) + 90))
        fig.update_layout(bargap=0.4, xaxis_title="images", legend=dict(traceorder="normal"))
        fig.update_yaxes(showgrid=False, ticks="", categoryorder="category descending")
        st.plotly_chart(fig, config=charts.PLOT_CONFIG, theme=None, key=f"ds_bar_{bench}")

        # ------------------------------------------------ category detail
        header.section("Category detail")
        cat = st.selectbox("Category", per_cat["category"].tolist(), key=f"ds_cat_{bench}")
        split_t = t[t["category"] == cat]
        tables.show(split_t[["split", "n_images", "n_normal", "n_defective", "n_unlabeled", "masks_present",
                             "masks_missing", "masks_withheld", "defect_types", "conditions", "evaluable_locally"]])

        recs = state.category_records(bench, cat)
        c1, c2 = st.columns([1, 1], gap="large")
        with c1:
            labelled = recs[recs["label"].notna()]
            by_def = labelled.groupby(["split", "defect_type"]).size().reset_index(name="images")
            st.markdown("**Images per defect type** (labelled splits)")
            tables.show(by_def)
        with c2:
            st.markdown("**Directory structure** (as indexed)")
            tree = recs.assign(folder=recs["image_path"].map(lambda p: "/".join(str(p).replace("\\", "/").split("/")[-3:-1])))
            tree_counts = tree.groupby("folder").size().reset_index(name="files")
            tables.show(tree_counts)
            if bench == config.AD2_BENCHMARK and recs["condition"].notna().any():
                cond = recs.groupby(["split", "condition"]).size().reset_index(name="images")
                st.markdown("**Lighting conditions** (parsed from filenames)")
                tables.show(cond)

        # ------------------------------------------------ previews
        header.section("Image previews", "Thumbnails of original files; masks shown where available")
        p1, p2, p3 = st.columns([1, 1, 1])
        splits = sorted(recs["split"].unique())
        with p1:
            sp = st.selectbox("Split", splits, index=splits.index("test") if "test" in splits else 0,
                              key=f"ds_split_{bench}_{cat}")
        sub = recs[recs["split"] == sp]
        dts = sorted(str(x) for x in sub["defect_type"].dropna().unique()) or ["(unlabeled)"]
        with p2:
            dt = st.selectbox("Defect type", dts, key=f"ds_dt_{bench}_{cat}_{sp}")
        with p3:
            nshow = st.slider("Images", 2, 12, 6, step=2, key=f"ds_n_{bench}_{cat}")
        sel = sub if dt == "(unlabeled)" else sub[sub["defect_type"].astype(str) == dt]
        sel = sel.head(nshow)
        if sp.startswith("test_private"):
            st.caption("Private test images: no label or mask is available locally.")
        cols = st.columns(min(6, max(1, len(sel))))
        for i, (_, r) in enumerate(sel.iterrows()):
            with cols[i % len(cols)]:
                try:
                    st.image(state.thumbnail(r["image_path"]), caption=r["filename"], width="stretch")
                    if r["mask_path"] and r["mask_status"] == "present":
                        st.image(state.thumbnail(r["mask_path"]), caption="ground-truth mask", width="stretch")
                except (OSError, PermissionError) as exc:
                    st.caption(f"{r['filename']}: {exc}")

        insp = config.INSPECTION_DIR / "figures" / f"samples_{bench}_{cat}.png"
        if insp.is_file():
            with st.expander("Dataset-inspection figure (results/dataset_inspection)"):
                st.image(str(insp), width="stretch")
