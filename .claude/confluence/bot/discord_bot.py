#!/usr/bin/env python3
"""디스코드 종합 카드의 메뉴·버튼을 받아 작업 카드를 보여 주는 봇.

confluence_summary.py --discord 가 차수 채널에 종합 카드를 올리고, 종합 JSON 을
SUMMARY_STORE 에 저장한다. 이 봇은 누가 메뉴를 고르거나 버튼을 누르면 그 저장본으로
작업 카드를 만들어, 누른 사람에게만 보이는 답장으로 띄운다(이전·다음은 그 답장을 바꾼다).

메뉴·버튼의 custom_id 는 `sum:<차수>:pick` / `sum:<차수>:go:<작업 번호>` 꼴이다. 봇은 등록해
둔 버튼 목록 없이 custom_id 만 읽으므로, 봇을 다시 켜도 예전 메시지의 버튼이 그대로 된다.

  uv run --project .claude/confluence/bot python .claude/confluence/bot/discord_bot.py
"""

import logging
import sys
from pathlib import Path

import discord

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import confluence_summary as cs  # noqa: E402

log = logging.getLogger("stity-summary-bot")


def view_from(rows: list[dict]) -> discord.ui.View:
    """REST 용 컴포넌트 dict 를 discord.py View 로 옮긴다. 콜백은 달지 않는다 — on_interaction 이 받는다."""
    view = discord.ui.View(timeout=None)
    for r, row in enumerate(rows):
        for c in row["components"]:
            emoji = c.get("emoji", {}).get("name")
            if c["type"] == 2 and c.get("url"):
                view.add_item(discord.ui.Button(label=c["label"], url=c["url"], emoji=emoji, row=r))
            elif c["type"] == 2:
                view.add_item(
                    discord.ui.Button(
                        label=c["label"], custom_id=c["custom_id"], emoji=emoji,
                        disabled=c.get("disabled", False), style=discord.ButtonStyle.secondary, row=r,
                    )
                )
            elif c["type"] == 3:
                view.add_item(
                    discord.ui.Select(
                        custom_id=c["custom_id"], placeholder=c["placeholder"], row=r,
                        options=[
                            discord.SelectOption(
                                label=o["label"], value=o["value"], description=o.get("description"),
                                emoji=o.get("emoji", {}).get("name"), default=o.get("default", False),
                            )
                            for o in c["options"]
                        ],
                    )
                )
    return view


class Bot(discord.Client):
    async def on_ready(self):
        log.info("연결됨: %s", self.user)

    async def on_interaction(self, it: discord.Interaction):
        if it.type != discord.InteractionType.component:
            return
        cid = (it.data or {}).get("custom_id", "")
        parts = cid.split(":")
        if len(parts) < 3 or parts[0] != "sum":
            return
        n, action = parts[1], parts[2]
        s = cs.load_store(n)
        if not s:
            await it.response.send_message(f"{n}차 종합 저장본이 없다. 다시 올려 달라고 알려 주세요.", ephemeral=True)
            return
        last = len(s["tasks"])
        if action == "pick":
            i = int(it.data["values"][0])
        elif action == "go":
            i = int(parts[3])
        else:
            await it.response.defer()
            return
        i = min(max(i, 1), last)
        embed = discord.Embed.from_dict(cs.task_embed(s, i))
        view = view_from(cs.task_components(s, i))
        # 상세 카드(나에게만 보이는 답장) 안에서 누른 것이면 그 답장을 바꾸고,
        # 채널의 종합 카드에서 고른 것이면 새 답장을 띄운다.
        if it.message is not None and it.message.flags.ephemeral:
            await it.response.edit_message(embed=embed, view=view)
        else:
            await it.response.send_message(embed=embed, view=view, ephemeral=True)
        log.info("%s 차 작업 %d — %s", n, i, it.user)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    token = cs.env_value("DISCORD_BOT_TOKEN")
    if not token:
        sys.exit("DISCORD_BOT_TOKEN 이 .env 에 없다.")
    Bot(intents=discord.Intents.none() | discord.Intents(guilds=True)).run(token, log_handler=None)


if __name__ == "__main__":
    main()
