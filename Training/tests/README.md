# Training 测试

先编译 Kernel，再从 Training 目录运行：

```powershell
python -m unittest discover -s tests -v
```

单独运行某一组：

```powershell
python -m unittest -v tests.test_encoder
python -m unittest -v tests.test_environment
python -m unittest -v tests.test_model
```

- test_encoder.py：编码、视角、掩码与约束校验。
- test_environment.py：C# 通信、复用 CommandDispatcher、重放、奖励和结束条件。
- test_model.py：网络、候选动作、权重存取与推理不更新参数。
- fixtures/：固定测试快照，纳入版本管理；不是训练轨迹。
- paths.py：统一定位 Kernel、Training、固定输入和临时输出。

环境和模型集成测试需要 Kernel/bin/Debug/net8.0-windows/BoardGame.dll；模型测试还需要 requirements-neural.txt。
临时文件集中创建在 Training/artifacts/tests 下，正常退出时清理。
