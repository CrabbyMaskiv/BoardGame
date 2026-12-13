# Kernel 回归测试

这是独立的控制台验证项目，无额外测试框架依赖。游戏项目不编译 tests 下的源文件。

在 Kernel 目录运行：

```powershell
dotnet run --project tests/BoardGame.Tests.csproj
```

也可以从其他目录传入 csproj 的绝对路径。入口根据构建目录定位 Kernel，角色配置仍读取 Kernel/Config。
Verify.cs 检查骰子种子、属性修饰器、角色配置、Buff、回合与 JSON 快照；失败时返回非零退出码。
生成的快照保存在 Kernel/artifacts/tests/snapshots，固定输入角色配置不会被修改。

旧的 `dotnet run -- verify` 已替换为上面的命令。
