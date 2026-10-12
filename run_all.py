"""Run every Task 14 notebook in order (needs: pip install jupyter nbconvert tensorflow ...).
Usage:  python run_all.py       The summary notebook runs last so it can read every phase's saved scores."""
import subprocess, sys

ORDER = ["01_why_deep_learning.ipynb", "02_softmax_dnn.ipynb", "03_sampled_softmax.ipynb", "04_gmf.ipynb",
         "05_mlp_neumf.ipynb", "06_side_features_embeddings.ipynb", "07_wide_and_deep.ipynb",
         "08_sequence_session_models.ipynb", "09_exercises.ipynb", "10_task14_final_scores_summary.ipynb"]
for nb in ORDER:
    print(f"\n=== running {nb} ===", flush=True)
    r = subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                        "--ExecutePreprocessor.timeout=7200", nb])
    if r.returncode != 0:
        sys.exit(f"FAILED: {nb}")
print("\nDone. Scores: results_task14/task14_overall_scores.csv / .md")
