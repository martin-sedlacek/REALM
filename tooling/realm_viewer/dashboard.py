"""Browse experiment reports, plots and videos."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import streamlit as st

from tooling.realm_viewer import analytics, dashboard_utils
from tooling.realm_viewer.columns import clean_perturbation, parse_list, timestep_column
from tooling.realm_viewer.plots import (
    model_series,
    plot_bayesian_violin,
    plot_dirichlet_progression_violin,
    plot_grouped_bars_with_symbols,
    plot_stage_frequency,
    plot_stage_frequency_per_task,
    plot_task_progression_timesteps_per_task,
    render_metric_bar_chart,
    render_model_legend,
    success_counts,
)
from tooling.realm_viewer.report import generate_comprehensive_report

st.set_page_config(layout="wide", page_title="Experiment Dashboard")

# Per-model marker and color, cycled in model-name order.
MARKERS = ['o', 's', '^', 'v', '<', '>', 'D', 'P', 'X', '*']
COLORS = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']

st.markdown("""
<style>
section[data-testid="stSidebar"] .stButton > button {
    text-align: left !important;
    background-color: transparent !important;
    border: none !important;
    border-radius: 4px !important;
    padding: 0.1rem 0.4rem !important;
    font-size: 0.875rem !important;
    width: 100% !important;
    color: inherit !important;
    white-space: nowrap !important;
    overflow: hidden !important;
    text-overflow: ellipsis !important;
    box-shadow: none !important;
    min-height: 0 !important;
    line-height: 1.6 !important;
}
section[data-testid="stSidebar"] .stButton > button:hover {
    background-color: rgba(151, 166, 195, 0.15) !important;
}
section[data-testid="stSidebar"] .stButton > button:focus {
    box-shadow: none !important;
    outline: none !important;
}
section[data-testid="stSidebar"] .stButton {
    margin-bottom: -0.6rem !important;
}
</style>
""", unsafe_allow_html=True)

LOGS_DIR = os.environ.get("REALM_LOGS", "logs")
VIDEOS_PER_PAGE = 6
VIDEO_COLUMNS = 3
TREE_MAX_DEPTH = 5
# Runs under logs/nvdata_box_frompolicy_* get one-click "Load" buttons.
NVDATA_BOX_PREFIX = "nvdata_box_frompolicy_"

for key, default in {
    "selected_runs": [],
    "selected_folders": set(),
    "expanded_folders": set(),
    "video_page": 0,
    "last_selected_runs": [],
    "search_query": "",
}.items():
    st.session_state.setdefault(key, default)

get_cached_subdirectories = st.cache_data(ttl=60)(dashboard_utils.get_subdirectories)
get_cached_is_experiment_folder = st.cache_data(ttl=60)(dashboard_utils.is_experiment_folder)
get_cached_reports = st.cache_data(ttl=10)(dashboard_utils.load_reports)
get_cached_videos = st.cache_data(ttl=10)(dashboard_utils.get_videos)
get_cached_experiment_metadata = st.cache_data(ttl=60)(dashboard_utils.load_experiment_metadata)

@st.cache_data(ttl=10)
def get_nvdata_box_frompolicy_experiments(logs_dir):
    experiments = []
    for name in dashboard_utils.get_subdirectories(logs_dir):
        if not name.startswith(NVDATA_BOX_PREFIX):
            continue
        root = os.path.join(logs_dir, name)
        for current_root, dirs, _files in os.walk(root):
            if dashboard_utils.is_experiment_folder(current_root):
                experiments.append(current_root)
                dirs.clear()
    return sorted(experiments, reverse=True)

def _toggle_folder(path):
    if path in st.session_state.expanded_folders:
        st.session_state.expanded_folders.discard(path)
    else:
        st.session_state.expanded_folders.add(path)

def _update_selection_recursive(path, val):
    """Select or clear ``path`` and every run below it."""
    if get_cached_is_experiment_folder(path):
        selected = set(st.session_state.selected_runs)
        if val:
            selected.add(path)
        else:
            selected.discard(path)
        st.session_state.selected_runs = sorted(selected)
        st.session_state[f"chk_{path}"] = val

    if val:
        st.session_state.selected_folders.add(path)
    else:
        st.session_state.selected_folders.discard(path)
    st.session_state[f"fold_{path}"] = val

    for d in get_cached_subdirectories(path):
        _update_selection_recursive(os.path.join(path, d), val)

def _on_folder_checkbox_change(path):
    _update_selection_recursive(path, st.session_state.get(f"fold_{path}", False))

def _on_experiment_checkbox_change(path):
    _update_selection_recursive(path, st.session_state.get(f"chk_{path}", False))

def _matches(name, search_query):
    return bool(search_query) and search_query.lower() in name.lower()

def has_experiments_recursively(base_path, search_query="", match_found_in_path=False):
    """Whether a run lies at or below ``base_path`` (with a search, one whose path matches it)."""
    match_found_in_path = match_found_in_path or _matches(os.path.basename(base_path), search_query)
    if get_cached_is_experiment_folder(base_path):
        return match_found_in_path or not search_query
    return any(has_experiments_recursively(os.path.join(base_path, d), search_query, match_found_in_path)
               for d in get_cached_subdirectories(base_path))

def render_tree(base_path, depth=0, search_query="", match_found_in_path=False):
    if depth > TREE_MAX_DEPTH:
        return
    for d in get_cached_subdirectories(base_path):
        full_path = os.path.join(base_path, d)
        current_match = match_found_in_path or _matches(d, search_query)
        if not has_experiments_recursively(full_path, search_query, current_match):
            continue

        is_exp = get_cached_is_experiment_folder(full_path)
        has_children = len(get_cached_subdirectories(full_path)) > 0 and not is_exp
        is_expanded = (full_path in st.session_state.expanded_folders) or (search_query != "")
        indent = "\u2003" * (depth * 2)

        if has_children:
            chevron = "▾" if is_expanded else "▸"
            label = f"{indent}{chevron} 📁 {d}"

            cols = st.sidebar.columns([0.15, 0.85])
            with cols[0]:
                st.session_state[f"fold_{full_path}"] = full_path in st.session_state.selected_folders
                st.checkbox("Select All", key=f"fold_{full_path}", on_change=_on_folder_checkbox_change, args=(full_path,), label_visibility="collapsed")
            with cols[1]:
                st.button(label, key=f"tree_{full_path}", on_click=_toggle_folder, args=(full_path,))
        elif is_exp:
            label = f"{indent}🔬 {d}"
            # Widget state is discarded when search or collapsed folders hide a run.
            st.session_state[f"chk_{full_path}"] = full_path in st.session_state.selected_runs
            st.sidebar.checkbox(label, key=f"chk_{full_path}", on_change=_on_experiment_checkbox_change, args=(full_path,))
        else:
            st.sidebar.markdown(
                f"<div style='padding-left:{depth * 1.5}rem; font-size:0.85rem; color:gray; "
                f"padding-top:0.1rem; padding-bottom:0.1rem;'>\u2003 📁 {d}</div>",
                unsafe_allow_html=True,
            )

        if has_children and is_expanded:
            render_tree(full_path, depth + 1, search_query, current_match)

def _video_prev_page():
    st.session_state.video_page = max(0, st.session_state.video_page - 1)

def _video_next_page():
    st.session_state.video_page += 1

@st.fragment
def render_video_section(video_paths, selected_tasks, selected_perts, run_paths=None):
    """Paginated video gallery; a fragment, so paging does not rerun the whole dashboard."""
    filtered_videos = dashboard_utils.filter_videos(video_paths, selected_tasks, selected_perts)

    if not filtered_videos:
        if video_paths:
            st.info("No videos match the selected filters.")
        else:
            if any(dashboard_utils.parquet_videos(run) for run in run_paths or ()):
                st.info("No MP4 videos found, but parquet videos are available. Use the **Unpack Parquet Videos** button above to view them.")
            else:
                st.info("No videos found.")
        return

    total_videos = len(filtered_videos)
    total_pages = max(1, -(-total_videos // VIDEOS_PER_PAGE))
    if st.session_state.video_page >= total_pages:
        st.session_state.video_page = total_pages - 1
    start_idx = st.session_state.video_page * VIDEOS_PER_PAGE
    end_idx = min(start_idx + VIDEOS_PER_PAGE, total_videos)

    nav1, nav2, nav3 = st.columns([1, 3, 1])
    with nav1:
        st.button("← Prev", on_click=_video_prev_page,
                  disabled=(st.session_state.video_page == 0))
    with nav2:
        st.markdown(
            f"<div style='text-align:center; padding-top:0.4rem;'>"
            f"Showing {start_idx + 1}–{end_idx} of {total_videos} videos "
            f"(Page {st.session_state.video_page + 1}/{total_pages})</div>",
            unsafe_allow_html=True,
        )
    with nav3:
        st.button("Next →", on_click=_video_next_page,
                  disabled=(st.session_state.video_page >= total_pages - 1))

    cols = st.columns(VIDEO_COLUMNS)
    for i, video_path in enumerate(filtered_videos[start_idx:end_idx]):
        with cols[i % VIDEO_COLUMNS]:
            st.video(video_path, format="video/mp4")
            st.caption(os.path.relpath(video_path, LOGS_DIR))

st.sidebar.header("Filter Data & Videos")

def _checkbox_filter(title, all_label, names, key_prefix):
    with st.sidebar.expander(title, expanded=False):
        if st.checkbox(all_label, value=False):
            return names
        return [name for name in names if st.checkbox(name, key=f"{key_prefix}{name}")]

def render_success_violins(stats, group_col, model_to_marker, model_to_color):
    """Success-rate posterior violins of ``success_counts`` rows, colored and marked per model."""
    labels, colors, symbols, model_names = model_series(stats, group_col, model_to_color, model_to_marker)
    fig = plot_bayesian_violin(labels, stats['sum'].tolist(), (stats['count'] - stats['sum']).tolist(), colors,
                               symbols=symbols, model_names=model_names, model_colors=model_to_color, fontsize=12)
    st.plotly_chart(fig, use_container_width=True)

selected_tasks = _checkbox_filter("Filter by Task", "All Tasks", dashboard_utils.SUPPORTED_TASKS, "chk_task_")
selected_perts = _checkbox_filter("Filter by Perturbation", "All Perturbations",
                                  dashboard_utils.SUPPORTED_PERTURBATIONS, "chk_pert_")

st.sidebar.markdown("---")

st.sidebar.title("Experiment Browser")
search_query = st.sidebar.text_input("Search Experiments", key="search_query", placeholder="e.g. baseline")

nvdata_box_runs = get_nvdata_box_frompolicy_experiments(LOGS_DIR)
if nvdata_box_runs:
    with st.sidebar.expander("NV-data box from-policy", expanded=True):
        for path in nvdata_box_runs:
            relative_path = os.path.relpath(path, LOGS_DIR)
            if st.button(f"Load {relative_path}", key=f"load_{path}", use_container_width=True):
                _update_selection_recursive(path, True)
                st.rerun()

if os.path.exists(LOGS_DIR):
    st.session_state[f"fold_{LOGS_DIR}"] = LOGS_DIR in st.session_state.selected_folders
    st.sidebar.checkbox("Select All Experiments", key=f"fold_{LOGS_DIR}", on_change=_on_folder_checkbox_change, args=(LOGS_DIR,))

render_tree(LOGS_DIR, search_query=search_query)

# Keep selections independently of which checkboxes are currently visible.
selected_runs = [path for path in st.session_state.selected_runs
                 if os.path.isdir(path) and get_cached_is_experiment_folder(path)]

if selected_runs:
    if sorted(selected_runs) != st.session_state.get('last_selected_runs', []):
        st.session_state.video_page = 0
        st.session_state.last_selected_runs = sorted(selected_runs)

    # Runs live at <logs>/<experiment>/<model>/<run>.
    all_reports = []
    all_videos = []
    for run_path in selected_runs:
        report = get_cached_reports(run_path)
        if report is not None:
            path_parts = os.path.relpath(run_path, LOGS_DIR).split(os.sep)
            report['model'] = path_parts[1] if len(path_parts) > 1 else "Unknown"
            all_reports.append(report)
        all_videos.extend(get_cached_videos(run_path))

    if all_reports:
        df_full = pd.concat(all_reports, ignore_index=True)
        df = dashboard_utils.filter_dataframe(df_full, selected_tasks, selected_perts)
    else:
        df_full = pd.DataFrame()
        df = pd.DataFrame()

    if len(selected_runs) == 1:
        path_parts = os.path.relpath(selected_runs[0], LOGS_DIR).split(os.sep)
        experiment_name = path_parts[0]
        model_name = path_parts[1] if len(path_parts) > 1 else "N/A"
    else:
        path_parts = os.path.relpath(os.path.commonpath(selected_runs), LOGS_DIR).split(os.sep)
        experiment_name = path_parts[0] if len(path_parts) > 0 and path_parts[0] != '.' else "Multiple Experiments"
        model_name = path_parts[1] if len(path_parts) > 1 else "Multiple Models"

    run_ids = [os.path.basename(run) for run in selected_runs]

    unique_models = sorted(df_full['model'].unique())
    model_to_marker = {model: MARKERS[i % len(MARKERS)] for i, model in enumerate(unique_models)}
    model_to_color = {model: COLORS[i % len(COLORS)] for i, model in enumerate(unique_models)}

    st.title("Experiment Dashboard")
    col_title, col_download, col_csv = st.columns([2, 1, 1])
    with col_title:
        st.markdown(f"<h3><b>Experiment:</b> {experiment_name}</h3><h3><b>Model:</b> {model_name}</h3>", unsafe_allow_html=True)
    with col_download:
        if st.button("📄 Generate PDF Report", width="stretch"):
            with st.spinner("Generating comprehensive PDF report..."):
                pdf_buffer = generate_comprehensive_report(df_full, model_to_marker, model_to_color)
                st.download_button(
                    label="⬇️ Download PDF",
                    data=pdf_buffer,
                    file_name=f"REALM_Report_{experiment_name.replace(' ', '_')}.pdf",
                    mime="application/pdf",
                    width="stretch"
                )
    with col_csv:
        csv_data = df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📊 Download CSV",
            data=csv_data,
            file_name=f"REALM_Data_{experiment_name.replace(' ', '_')}.csv",
            mime="text/csv",
            width="stretch"
        )

    if len(run_ids) == 1:
        st.markdown(f"<h3><b>Run ID:</b> {run_ids[0]}</h3>", unsafe_allow_html=True)
    else:
        with st.expander(f"Selected {len(run_ids)} Runs"):
            st.write(", ".join(run_ids))

    st.divider()

    st.header("Experiment Status")
    try:
        # metadata.json sits in the experiment folder, two levels above a run.
        exp_path_for_meta = os.path.dirname(os.path.dirname(selected_runs[0]))
        metadata, err = get_cached_experiment_metadata(exp_path_for_meta)
        if metadata:
            tasks_indices = metadata.get("task_ids", [])
            perts_indices = metadata.get("perturbation_ids", [])
            required_repeats = metadata.get("repeats", 0) * len(selected_runs)
            st.markdown(f"**Target Configuration (from {os.path.basename(exp_path_for_meta)}/metadata.json):**\n"
                        f"* Tasks: {tasks_indices}\n"
                        f"* Perturbations: {perts_indices}\n"
                        f"* Repeats per run: {metadata.get('repeats', 0)}")

            status, msg = dashboard_utils.check_experiment_status(df, tasks_indices, perts_indices, required_repeats)
            if status:
                st.success("✅ All required tasks and perturbations evaluated with sufficient samples across all selected runs.")
            else:
                st.error("❌ Missing evaluations.")
                with st.expander("Missing Combinations", expanded=False):
                    _, found, missing = msg.partition("Missing evaluations:\n")
                    st.write("\n".join(f"- {item}" for item in missing.split("\n") if item.strip()) if found else msg)
        else:
            st.warning(f"Could not load metadata to check experiment status. {err}")

    except Exception as e:
        st.error(f"Error in Experiment Status: {e}")

    st.divider()

    if df is not None and not df.empty:
        render_model_legend(model_to_marker, model_to_color)

    st.header("Success Metrics")
    try:
        if df is not None and not df.empty:
            c1, c2 = st.columns(2)

            with c1:
                st.subheader("Success Rate per Task")
                if 'binary_SR' in df.columns:
                    # Per (task, model), then one "All Tasks (Mean)" violin per model.
                    stats = pd.concat([success_counts(df), success_counts(df.assign(task="All Tasks (Mean)"))],
                                      ignore_index=True)
                    render_success_violins(stats, 'task', model_to_marker, model_to_color)

            with c2:
                st.subheader("Success Rate per Perturbation")
                df['clean_pert'] = df['perturbation'].apply(clean_perturbation)
                if 'binary_SR' in df.columns:
                    render_success_violins(success_counts(df, 'clean_pert'), 'clean_pert', model_to_marker,
                                           model_to_color)
                else:
                    st.info("No binary_SR column found for plots.")

            st.divider()
            c3, c4 = st.columns(2)

            with c3:
                st.subheader("Task Progression per Task")
                if 'task_progression' in df.columns:
                    fig = plot_dirichlet_progression_violin(
                        df,
                        group_col='task',
                        model_to_color=model_to_color,
                        model_to_marker=model_to_marker,
                        show_average=True,
                    )
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("No task_progression column found for plots.")

            with c4:
                st.subheader("Task Progression per Perturbation")
                if 'task_progression' in df.columns:
                    fig = plot_dirichlet_progression_violin(
                        df,
                        group_col='clean_pert',
                        model_to_color=model_to_color,
                        model_to_marker=model_to_marker,
                    )
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("No task_progression column found for plots.")

            st.divider()

            c5, c6 = st.columns(2)
            with c5:
                st.subheader("Failure Stage Frequency")
                fig = plot_stage_frequency(df, model_to_marker=model_to_marker, model_to_color=model_to_color)
                st.plotly_chart(fig, use_container_width=True)

            with c6:
                st.subheader("Failure Stage Frequency per Task")
                fig = plot_stage_frequency_per_task(df, model_to_marker=model_to_marker, model_to_color=model_to_color)
                st.plotly_chart(fig, use_container_width=True)

            st.caption("*Note: Data for perturbation 'SB-VRB' is excluded from the 'Failure Stage Frequency per Task' plot.*")

            st.divider()

            st.header("Auxiliary metrics")

            with st.expander("Metric Interpretations (How to read these numbers?)"):
                st.markdown(r"""
                These metrics are computed from joint positions ($q$) and time steps ($dt$) using numerical differentiation:

                *   **Joint Velocity Variance** ($rad^2/s^2 \cdot samples$): Measures total velocity variation over the rollout ($ \sum (v - \bar{v})^2 $). Higher values indicate oscillating or non-smooth speed profiles.
                *   **Joint Acceleration Variance** ($rad^2/s^4 \cdot samples$): Measures the consistency of acceleration. High values indicate frequent changes in force, often seen as vibration or jitter.
                *   **Jerk (Joint/Cartesian)** ($rad/s^3$ or $m/s^3$): The time derivative of acceleration ($da/dt$). Represents the "shakiness" of the motion. High jerk is mechanically damaging and indicates poor control stability.
                *   **Path Length** ($rad$ or $m$): The total distance traveled in joint space or Cartesian space ($ \sum ||\Delta q|| $). Lower is more efficient; high values suggest the robot is "wandering" or taking an inefficient route.
                *   **Collisions/Drops**: Raw count of safety or reliability failures during the rollout. Ideally should be zero.
                """)

            c7, c8 = st.columns(2)
            with c7:
                st.subheader("Time to Completion per Task (Successful Only)")
                if 'task_progression' in df.columns:
                    col_name = timestep_column(df)
                    if col_name:
                        success_df = df[df['task_progression'] == 1].copy()
                        if not success_df.empty:
                            try:
                                # The last stage-completion step of each successful rollout.
                                success_df['completion_time'] = success_df[col_name].apply(parse_list).apply(
                                    lambda x: x[-1] if isinstance(x, list) and len(x) > 0 else 0)
                                task_time = success_df.groupby(['task', 'model'])['completion_time'].mean().reset_index()
                                task_time = task_time.sort_values(['task', 'model'])
                                labels, colors, symbols, model_names = model_series(task_time, 'task', model_to_color, model_to_marker)
                                fig = plot_grouped_bars_with_symbols(labels, task_time['completion_time'].tolist(), colors, symbols, model_names, model_colors=model_to_color, ylabel="Average Completion Time")
                                st.plotly_chart(fig, use_container_width=True)
                            except Exception as e:
                                st.error(f"Error parsing timestamps: {e}")
                        else:
                            st.info("No successful runs (task_progression == 1) to calculate time to completion.")
                    else:
                        st.info("Required column for timestamps not found.")
                else:
                    st.info("Required column 'task_progression' not found.")

            with c8:
                st.subheader("Stage Timesteps per Task")
                fig = plot_task_progression_timesteps_per_task(df, model_to_marker=model_to_marker, model_to_color=model_to_color)
                st.plotly_chart(fig, use_container_width=True)

            st.caption("*Note: Data for perturbation 'SB-VRB' is excluded from the 'Stage Timesteps per Task' plot.*")

            st.divider()

            metric_pairs = [
                [("joint_vel_var", "Joint Velocity Variance", "Mean Variance (rad²/s²·samples)", "lightblue"),
                 ("joint_acc_var", "Joint Acceleration Variance", "Mean Variance (rad²/s⁴·samples)", "lightblue")],
                [("joint_jerk", "Joint Jerk", "Mean Jerk (rad/s³)", "lightblue"),
                 ("cart_jerk", "Cartesian Jerk", "Mean Jerk (m/s³)", "lightblue")],
                [("joint_path_length", "Joint Path Length", "Mean Path Length (rad)", "lightgreen"),
                 ("cart_path_length", "Cartesian Path Length", "Mean Path Length (m)", "lightgreen")],
                [("collisions_env", "Environment Collisions", "Count", "salmon"),
                 ("object_drops", "Object Drops", "Count", "salmon")],
            ]
            for row, pair in enumerate(metric_pairs):
                if row:
                    st.divider()
                for column, (metric, title, ylabel, color) in zip(st.columns(2), pair):
                    with column:
                        render_metric_bar_chart(df, metric, title, ylabel, model_to_marker,
                                                model_to_color, color=color)

        else:
            if df is not None:
                st.info("No data matches the selected filters.")
            else:
                st.info("No data available.")
    except Exception as e:
        st.error(f"Error in Plots: {e}")

    st.header("Causal Insights")

    with st.expander("How this analysis works — methodology & thresholds", expanded=False):
        st.markdown(Path(__file__).with_name("analytics.md").read_text())

    try:
        if df_full is not None and not df_full.empty:
            findings = analytics.run_all_analytics(df_full, min_cell_size=10)
            if findings:
                for f in findings:
                    st.markdown(f"- {f['headline']}")
            else:
                st.info("Not enough data to compute causal insights (need ≥10 trials per cell).")
        else:
            st.info("No data available for analysis.")
    except Exception as e:
        st.error(f"Error computing causal insights: {e}")

    st.header("Aggregated Reports")
    try:
        if df is not None:
            st.write(f"Showing {len(df)} rows.")
            st.dataframe(df, height=300)
        else:
            st.info("No reports found.")
    except Exception as e:
        st.error(f"Error in Aggregated Reports: {e}")

    vid_col1, vid_col2 = st.columns([1, 1])
    with vid_col1:
        st.header("Videos")

    parquets = [path for run in selected_runs for path in dashboard_utils.parquet_videos(run)]
    if parquets:
        with vid_col2:
            st.write("")
            if st.button("📦 Unpack All Parquet Videos", width="stretch"):
                # Unpack every file (a list, not any(), so no short-circuit); MP4s land next to their parquet.
                unpacked = [dashboard_utils.unpack_parquet_videos(path, os.path.dirname(path))[0] for path in parquets]
                if any(unpacked):
                    st.success("Successfully unpacked parquet videos!")
                    st.cache_data.clear()
                    st.rerun()
                else:
                    st.error("Failed to unpack any parquet videos.")

    render_video_section(all_videos, selected_tasks, selected_perts, run_paths=selected_runs)
else:
    if not os.path.exists(LOGS_DIR):
        st.error(f"Logs directory '{LOGS_DIR}' not found.")
    else:
        st.info("Please select an experiment from the sidebar.")
