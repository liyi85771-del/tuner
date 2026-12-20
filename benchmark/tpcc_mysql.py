import re


path = ""
cmd = "docker exec tpcc-mysql ./tpcc_start -h127.0.0.1 -P{port} -dtpcc1000 -uroot -p{db_user_pwd} -w1 -c32 -r10 -l10"


def parse_tpcc_result(content):
    result = {}

    # 提取 TpmC
    tpmc_match = re.search(r"<TpmC>\s+([0-9.]+)", content)
    if tpmc_match:
        result["tpmC"] = float(tpmc_match.group(1))

    # 提取 avg_rt 并映射到事务名
    txn_map = {"0": "New-Order", "1": "Payment", "2": "Order-Status", "3": "Delivery", "4": "Stock-Level"}

    result["avg_latency_ms"] = {}
    for match in re.finditer(r"\[(\d)\].*?avg_rt:\s*([0-9.]+)", content):
        txn_id, avg_rt = match.groups()
        txn_name = txn_map.get(txn_id, f"txn_{txn_id}")
        result["avg_latency_ms"][txn_name] = float(avg_rt)

    return result


def run(remote_server):
    stdout, stderr = remote_server.exec_command_sync(cmd)
    if "FATAL" in stdout or "FATAL" in stderr:
        raise RuntimeError("tpcc-mysql execution failed")
    result = parse_tpcc_result(stdout)
    qps = result["tpmC"]
    tps = result["tpmC"]
    lat = result["avg_latency_ms"]["New-Order"]
    return [tps, lat, qps]
