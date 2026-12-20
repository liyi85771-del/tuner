"""Set CBTUNE_CONFIG to a local JSON file; no connections occur on import."""
import json
import os
from envs.cbtune_env import CBTuneEnv


def make_env():
    with open(os.environ["CBTUNE_CONFIG"],encoding="utf-8") as f: config=json.load(f)
    if config.get("database","mysql")!="mysql":
        raise ValueError("Bundled openGauss driver contains MySQL commands; supply a verified custom factory")
    from envs.mysql import new_db_agent
    import benchmark
    db=new_db_agent(config["db_info"],config["tuning_list"],config["benchmark_cmd"])
    try:
        bm=benchmark.get_benchmark_instance(config["benchmark_script"],config.get("benchmark_path",""),
            config["benchmark_cmd"],config["db_info"])
        return CBTuneEnv(db,bm,config["metric_names"],config.get("alpha",1.))
    except Exception:
        db.close()
        raise
