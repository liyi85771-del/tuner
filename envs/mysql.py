import threading
import time
from . import knobs
from utils.cmd_executor import ExecutorFactory
from .knob import load_knobs_from_json_file

value_type_metrics = [
    "lock_deadlocks",
    "lock_timeouts",
    "lock_row_lock_time_max",
    "lock_row_lock_time_avg",
    "buffer_pool_size",
    "buffer_pool_pages_total",
    "buffer_pool_pages_misc",
    "buffer_pool_pages_data",
    "buffer_pool_bytes_data",
    "buffer_pool_pages_dirty",
    "buffer_pool_bytes_dirty",
    "buffer_pool_pages_free",
    "trx_rseg_history_len",
    "file_num_open_files",
    "innodb_page_size",
]


def check_special_character(phrase):
    """
    This function checks whether a phrase contains invalid characters.
    This function is used for security verification to prevent potential security risks.

    :param phrase: String type. Phrase to be checked
    :raise: Raise SecurityError if security risks exists.
    """
    check_list = (
        " ",
        "|",
        ";",
        "&",
        "$",
        "<",
        ">",
        "`",
        "\\",
        "'",
        '"',
        "{",
        "}",
        "(",
        ")",
        "[",
        "]",
        "~",
        "*",
        "?",
        "!",
        "\n",
    )
    if phrase.strip() == "":
        return


def new_db_agent(db_info, knobs_file, cmd=None):
    return DB_Agent(
        container_name=db_info["container_name"],
        db_name=db_info["db_name"],
        db_port=db_info["port"],
        db_user=db_info["db_user"],
        db_user_pwd=db_info["db_user_pwd"],
        host=db_info["host"],
        host_user=db_info["host_user"],
        host_user_pwd=db_info["host_user_pwd"],
        ssh_port=db_info["ssh_port"],
        knobs_file=knobs_file,
        cmd=cmd,
    )


class DB_Agent:
    def __init__(
        self,
        host,
        host_user,
        host_user_pwd,
        db_user,
        db_user_pwd,
        db_name,
        db_port,
        container_name,
        knobs_file,
        ssh_port=22,
        cmd=None,
    ):
        self.ssh = (
            ExecutorFactory()
            .set_host(host)
            .set_user(host_user)
            .set_pwd(host_user_pwd)
            .set_port(ssh_port)
            .get_executor()
        )
        if len(knobs.KNOBS) < 57:
            knobs.init_knobs(57 - 16)
        self.host = host
        self.host_user = host_user
        self.db_user = host_user if not db_user else db_user
        self.db_user_pwd = db_user_pwd
        self.db_name = db_name
        self.db_port = db_port
        self.container_name = container_name
        self.cmd = cmd
        self.knobs = load_knobs_from_json_file(knobs_file)
        self.ordered_knob_list = self.knobs.names()
        self.value_type_metrics = value_type_metrics
        self.set_knobs_to_default()

    def is_alive(self):
        try:
            stdout, stderr = self.exec_command_on_host("docker inspect -f '{{.State.Status}}' " + self.container_name)
            if "running" not in stdout:
                print(f"Error: databse is not alive and the status is {stdout}")
                return False
        except Exception as e:
            print(f"Error: databse is not alive and the exception is {e}")
            return False
        return True

    def exec_command_on_host(self, cmd, timeout=60, ignore_status_code=False):
        stdout, stderr = self.ssh.exec_command_sync(cmd, timeout=timeout)
        return stdout, stderr

    def _get_internal_metrics(self, internal_metrics):
        """
        Args:
            internal_metrics: list,
        Return:

        """
        _counter = 0
        _period = 5
        count = 10 / 5

        def collect_metric(counter):
            counter += 1
            timer = threading.Timer(_period, collect_metric, (counter,))

            timer.start()
            if counter >= count:
                timer.cancel()
            try:
                data = self.get_internal_metrics()
                if data is not None and len(data) > 0:
                    internal_metrics.append(data)
            except Exception as err:
                print("[GET Metrics]Exception:" + err)

        collect_metric(_counter)

        return internal_metrics

    def get_knob_normalized_vector(self):
        nv = list()
        for name in self.ordered_knob_list:
            val = self.get_knob_value(name)
            nv.append(self.knobs[name].to_numeric(val))
        return nv

    def get_default_normalized_vector(self):
        """
        In order to get the initial performance and rollback the settings while tuning is finished.
        :return: the vector that normalized from original/initial knobs.
        """
        nv = list()
        for name in self.ordered_knob_list:
            val = self.knobs[name].user_set
            nv.append(self.knobs[name].to_numeric(val))
        return nv

    def set_innodb_buffer_pool_size(self, size):
        nv = self.get_default_normalized_vector()
        cnf = "[mysqld]\nmax_connections=256\ninnodb_use_native_aio=0\n"
        for i, val in enumerate(nv):
            name = self.ordered_knob_list[i]
            knob = self.knobs[name]
            if name == "innodb_buffer_pool_size":
                val = str(size)
            else:
                val = knob.to_string(val)
            cnf = cnf + name + "=" + val + "\n"
        self.exec_command_on_host("echo '{}' > ~/SJH/docker/".format(cnf) + self.container_name + "/my.cnf")
        return self.restart()

    def set_knobs_to_default(self):
        # knobs_dict = knobs.get_init_knobs()
        # cnf = "[mysqld]\ninnodb_use_native_aio=0\n"
        # for knob, value in knobs_dict.items():
        #     cnf += knob + "=" + str(value) + "\n"
        # self.exec_command_on_host(
        #     "echo '{}' > ~/SJH/docker/".format(cnf) + self.container_name + "/my.cnf"
        # )
        # return self.restart()
        self.set_knob_normalized_vector(self.get_default_normalized_vector())

    def set_knob_normalized_vector(self, nv):
        cnf = "[mysqld]\nmax_connections=256\ninnodb_use_native_aio=0\n"
        for i, val in enumerate(nv):
            name = self.ordered_knob_list[i]
            knob = self.knobs[name]
            cnf = cnf + name + "=" + knob.to_string(val) + "\n"
        # cnf = "[mysqld]\ninnodb_use_native_aio=0\n"
        # knobs_dict = knobs.gen_continuous(nv)
        # for knob, value in knobs_dict.items():
        #     cnf += knob + "=" + str(value) + "\n"
        self.exec_command_on_host("echo '{}' > ~/SJH/docker/".format(cnf) + self.container_name + "/my.cnf")
        return self.restart()

    def get_internal_metrics(self):
        deadline = time.monotonic() + 60
        while not self.is_alive():
            if time.monotonic() >= deadline:
                raise TimeoutError("database metrics connection timed out")
            time.sleep(1)
        sql = "SELECT name,count FROM INFORMATION_SCHEMA.INNODB_METRICS where status='enabled' ORDER BY NAME"
        cmd = 'docker exec {container_name} mysql -u {db_user} -p{db_user_pwd} -e "{sql}"'.format(
            container_name=self.container_name,
            db_user=self.db_user,
            db_user_pwd=self.db_user_pwd,
            sql=sql,
        )
        stdout, stderr = self.exec_command_on_host(cmd)

        # 去掉表头，并构造元组列表
        internal_metrics = [
            tuple([line.split("\t")[0], int(line.split("\t")[1])]) for line in stdout.strip().split("\n")[1:]
        ]

        return dict(internal_metrics)

    def reset(self):
        c_index = self.container_name[-1]
        self.exec_command_on_host("/root/SJH/docker/reset_container.sh -n {}".format(c_index), timeout=1000)
        self.set_knobs_to_default()

    def restart(self):

        stdout, stderr = self.exec_command_on_host(
            "docker restart {container_name}".format(container_name=self.container_name),
            ignore_status_code=True,
        )
        time.sleep(3)

        # if not self.is_alive():
        #     return False

        ready_msg = "ready for connections"
        t1 = time.perf_counter()
        while True:
            _, stderr = self.exec_command_on_host(
                "docker logs --tail 5 " + self.container_name,
            )
            cost = time.perf_counter() - t1
            if ready_msg in stderr:

                # print(f"Database restart time is: {cost}")
                return True
            elif cost > 350:
                print(f"Error: database restart time too long: {cost}")
                return False
            time.sleep(2)

        return self.is_alive()

    def close(self):
        self.ssh.close()
