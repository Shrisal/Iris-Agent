from pipeline.runner import run_job
def run_all(items): return [run_job(*it) for it in items]
