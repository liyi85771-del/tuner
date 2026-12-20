# CBTune

基于 PyTorch 的数据库参数调优项目，包含经验回放、CoDA 数据增强和 MySQL 基准测试接口。

## 运行

在独立测试环境中安装依赖，准备好测试数据库和对应的基准测试工具。调优会修改数据库参数，请勿直接连接生产实例。

~~~powershell
python -m pip install numpy torch scipy prettytable paramiko
python cbtune.py --help
$env:CBTUNE_CONFIG = "C:\private\config.json"
python cbtune.py --factory cbtune_factory:make_env
~~~

配置文件需提供 db_info、tuning_list、benchmark_cmd、benchmark_script 和 metric_names，详见 [环境工厂](cbtune_factory.py)。请将包含凭据的文件保存在仓库外。

## 许可

本项目采用 Mulan PSL v2。部分代码来自 openGauss，原版权和许可声明保留在对应源文件中。
