# large启动时loading.json序列化失败修复

日期：2026-11-27，Asia/Shanghai。本次用户返回了子进程的原始Traceback，而非只有Notebook外层异常。

## 本次已定位的根因

运行包317c141850ea（11/26的_05）在formal_large.py调用write_json(run/'loading.json', loading)处失败：TypeError: Object of type set is not JSON serializable。Transformers加载报告包含Python集合，旧通用JSON写入器没有处理集合。该位置在首次参数更新之前；本次退出不能算作已训练，也没有产生可续训的完整断点。

formal_startup.launch_logged最后的RuntimeError是在转达子进程非零退出码，不是另一项模型错误。日志中classifier.weight/bias缺失意味着新建二分类头，cls.*多余属于预训练头；它们符合这次下游分类加载预期。不能据此认定所有旧失败均为同一根因。

## 修复范围

formal_large.py的write_json使用严格的json_default：set/frozenset转为稳定排序的数组，递归由JSON编码器处理；保留原报告对象，不以default=str掩盖未知对象。未知类型和非有限数字仍拒绝。先完整序列化，再写临时文件并replace，失败不覆盖旧JSON。

学生核心与训练配方未改。原源码备份位于D:/Desktop/校/DSH_tools/_backup/macbert_loading_json_20261127_100649/。旧包与历史记录保留，新包独立生成于artifacts/w10/formal_large_candidate_20261127_01/。

## 回归验证入口

使用D:/Code/python-journey/.venv-qwen313/Scripts/python.exe执行：

- colab/test_formal_serialization.py：复现集合错误；嵌套集合与稳定输出；未知类型拒绝并保留旧文件；非有限数字拒绝；实际Transformers微型BERT加载报告保存。
- colab/test_formal_startup.py：初始化失败重试、日志保留、有效/损坏/未发布断点保护等6项检查。
- 从新ZIP解压副本验证源码、Notebook语法/ZIP指纹、原始数据；模拟旧残留归档后保存带集合的loading报告，见包目录zip_verification.json。

微型BERT是随机初始化的1层16维测试夹具，不是large训练，也不用于报告LCQMC成绩。使用BertForPreTraining保留pooler及预训练头，再用BertForSequenceClassification.from_pretrained加载，以覆盖实际库接口；本地Transformers为5.22.1。

## 用户操作与未完成项

使用11/27新包配套Notebook/ZIP，保留现有GPU运行时和/content/models缓存即可；执行前3个代码格，第三格填原RUN_NAME。日志文件名末尾的随机串属于日志编号，不要当作RUN_NAME的一部分。第四格会将仅含初始化资料、无断点的旧目录完整归档，再从零开始验收前两步。若发现断点或其他证据则按状态停止或走resume，不自动覆盖。

修复及本地测试不能代替真实large GPU的2步保存、退出、新进程恢复到3步。仍须取得GPU_RESUME_OK后才长跑epoch1及完整dev。真实训练、正式dev及本人理解验收独立记录；不宣称这次修复已证明整轮训练必然成功。今天只推进这条启动故障，不扩展批次搜索或新增学生核心项。
