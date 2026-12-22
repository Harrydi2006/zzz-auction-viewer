"""Only approved field names can cross the boundary into a public reply."""
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen

FIELDS = {
    "version": "助手版本号",
    "clue": "线索显示情况（文字未出现、格盘轮廓未更新，或品质/品类有误）及下一轮是否恢复",
    "display": "异常发生时的小窗提示文字",
    "steps": "触发步骤、预期结果与实际结果",
    "window": "窗口模式、分辨率及显卡型号",
    "startup": "Windows 版本、启动停在哪一步及脱敏后的错误提示",
    "diagnostic": "异常发生时打开「设置 → 导出诊断」，检查并移除个人信息后粘贴诊断文字",
    "match": "若对局已结束，在「日志 → 选择对应对局 → 导出本局诊断包」保存 JSON，仅回复是否可私下提供",
}


def render(keys):
    if not isinstance(keys, list) or not 1 <= len(keys) <= 4:
        return None
    if not all(isinstance(k, str) and k in FIELDS for k in keys):
        return None
    items = "\n".join("- " + FIELDS[k] for k in dict.fromkeys(keys))
    return ("### 待补充信息 · AI 自动回复\n\n请补充以下信息，已提供的项目可跳过。\n\n"
            + items + "\n\n**隐私提示**　本页公开可见，请勿上传原始日志、整局诊断包、"
            "截图、账号信息或完整路径。")


def publish():
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    if event.get("action") != "opened" or os.environ["GITHUB_EVENT_NAME"] != "issues":
        return
    issue = event["issue"]
    body = render(json.loads(os.environ["FIELDS"]))
    if not body or issue["user"]["type"] != "User":
        return
    url = f"https://api.github.com/repos/{os.environ['GITHUB_REPOSITORY']}/issues/{int(issue['number'])}"
    headers = {"Authorization": "Bearer " + os.environ["GH_TOKEN"], "Content-Type": "application/json"}
    with urlopen(Request(url, headers=headers), timeout=20) as response:
        current = json.load(response)
    if (current["state"] != "open" or current["locked"] or current["comments"]
            or any(current[k] != issue[k] for k in ("title", "body", "updated_at"))):
        return
    data = json.dumps({"body": body}).encode()
    with urlopen(Request(url + "/comments", data=data, headers=headers), timeout=20) as response:
        print("Comment", json.load(response)["id"])


if __name__ == "__main__":
    publish()
