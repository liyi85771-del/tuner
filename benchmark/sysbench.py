# Copyright (c) 2022 Huawei Technologies Co.,Ltd.
#
# openGauss is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#
#          http://license.coscl.org.cn/MulanPSL2
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


# WARN: You should first install the sysbench test tool on the system,
# then fill in the following path and cmd.
import contextvars


path = ""
type = "oltp_read_only"
cmd = (
    "sysbench %s --db-driver=mysql --mysql-db={db} --mysql-user={user} --mysql-password={password} --mysql-host={host} --time=30 --threads=2 --report-interval=3 --forced-shutdown=1 run"
    % type
)
# private_var = contextvars.ContextVar("private_var", default="Default value")


def run(remote_server):
    # cmd = private_var.get()
    stdout, stderr = remote_server.exec_command_sync(cmd)
    if "FATAL" in stdout or "FATAL" in stderr:
        raise RuntimeError("sysbench execution failed")

    qps = float(stdout.split("queries:")[1].split("(")[1].split("per")[0].strip())
    tps = float(stdout.split("transactions:")[1].split("(")[1].split("per")[0].strip())
    lat = float(stdout.split("percentile:")[1].split("sum")[0].strip())
    return [tps, lat, qps]
