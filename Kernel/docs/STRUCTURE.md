# 目录结构

```text
Board Game/
├─ Kernel/
│  ├─ BoardGame.csproj           游戏项目
│  ├─ Program.cs                 控制台/训练启动入口
│  ├─ build.ps1                  dotnet 构建脚本
│  ├─ src/
│  │  ├─ Core/                  比赛、球员、状态、骰子、回合与基础接口
│  │  ├─ Skills/                技能实现
│  │  ├─ Buffs/                 Buff 与属性效果
│  │  ├─ Transform/             坐标、向量和碰撞体
│  │  ├─ Debugging/             命令分派、控制台循环与历史回放窗口
│  │  ├─ IO/                    角色配置读取和快照序列化
│  │  └─ TrainingBridge/        JSON 协议、适配器和训练交互
│  ├─ Config/                   运行所需角色配置，路径不变
│  ├─ tests/                    独立 BoardGame.Tests.csproj、验证代码
│  ├─ docs/                     规则书、项目提案、目录说明
│  ├─ artifacts/
│  │  ├─ tests/                 新生成的测试快照
│  │  └─ legacy-validation/     原 .validation-bin 的完整内容
│  ├─ bin/、obj/                SDK 构建产物
│  └─ publish/                  已有发布产物
└─ Training/
   ├─ train.py                  对局采集入口
   ├─ environment.py            内核进程通信
   ├─ encoder.py、vocabulary.json 状态与动作编码
   ├─ model.py、policy.py        网络和动作选择
   ├─ requirements*.txt          依赖
   ├─ tests/
   │  ├─ test_*.py              三组回归测试
   │  ├─ paths.py               测试路径定义
   │  └─ fixtures/              固定快照输入
   ├─ examples/                 用户可用的动作/训练配置示例
   ├─ docs/                     BRIDGE.md、MODEL.md
   └─ artifacts/
      ├─ tests/                 测试临时文件
      ├─ encoder/               编码器生成的数据
      └─ runs/                  默认轨迹和模型权重输出
```

移动 C# 文件不改变命名空间或技能注册名；BoardGame.csproj 位置及游戏 DLL 路径保持不变。
测试项目引用游戏项目，通过项目引用使用必要的 internal 成员；生产程序集不含测试代码。
Training 的六个 Python 实现文件保留在项目根目录，原有导入和直接运行入口不变。

固定测试输入放 tests/fixtures，用户示例放 examples，可重新生成的输出放 artifacts；artifacts、bin、obj 均在忽略规则中。
已有验证文件与模型没有删除，原 Kernel/.validation-bin 整体搬至 artifacts/legacy-validation。
Config/player_debug.json 和 player_example.json 仍保留原位置，因为它们也可被人工调试和外部配置引用。
publish 是此前发布的副本，重新发布前不代表最新代码。
