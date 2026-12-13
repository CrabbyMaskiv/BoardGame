# BoardGame

[Kernel](Kernel/README.md) 实现桌游规则与对局引擎。[Training](Training/README.md) 通过 JSON 接口运行对局并训练模型。两个目录需要保持同级，接口和训练端的配套改动建议一起提交。

## 首次运行

在 Windows 上安装 .NET 8 SDK 和 Python 3.11，在仓库根目录打开 PowerShell 并运行

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r Training/requirements-neural.txt
.\check.ps1
```

## 日常开发

工作区干净时，从最新 main 创建分支。以下示例修改 Kernel 说明文件，提交前请换成实际改动路径和说明。

```powershell
git switch main
git pull --ff-only
git switch -c feature/update-rules
# 编辑文件后运行
.\check.ps1
git status --short
git add -- Kernel/README.md
git diff --cached
git commit -m "更新规则说明"
git push -u origin HEAD
```

在 GitHub 上从该分支向 main 发起 Pull Request。合并后切回 main 并执行 `git pull --ff-only`。

## 查找和撤销改动

用 `git log --oneline --decorate -20` 查找提交，再用 `git show <提交号>` 核对内容。要撤销已合并的普通提交，在最新 main 上新建分支，执行 `git revert <提交号>`，测试后推送并发起 Pull Request。此操作保留历史记录。

根目录默认只跟踪两个项目和指定的仓库文件。新增根目录文件时检查 .gitignore。个人文档、构建产物、模型和训练输出留在本地，需另行备份。
