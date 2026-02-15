import os
import logging
import chainlit as cl
from mcp import ClientSession
import re
from ui_app.steps import (
    step_parse,
    handle_count_metal_oxides,
    handle_is_thermo_stable_pretty,
    handle_list_stable,
    handle_refinement_followup,
    handle_thermodynamic_action,   # ✅ 新增
    is_refinement_intent,
    require_history_df,
    handle_filter_by_elements_not_mention_stable,
     handle_list_stable_and_filter_elements,
)
from ui_app.helpers import render_table_page

logging.basicConfig(level=logging.INFO)
MCP_NAME = os.getenv("MCP_NAME", "pourbaix")

def _has_contain_intent(t: str) -> bool:
    return bool(re.search(r"(?i)\b(contain|contains|containing|with|include|including)\b", t)) or ("含" in t) or ("包含" in t)

def _has_thermo_stable_intent(t: str) -> bool:
    return bool(re.search(r"(?i)\b(stable|stability|thermo|thermodynamic|ehull|hull|icsd)\b", t)) or ("热力学" in t) or ("稳定" in t)

@cl.on_mcp_connect
async def on_mcp_connect(connection, session: ClientSession):
    tools = await session.list_tools()
    names = [t.name for t in tools.tools]

    # 只在后台打印，不显示在UI
    print(f"MCP connected: {connection.name}")
    print(f"Tools: {names}")


@cl.action_callback("table_prev")
async def on_table_prev(action: cl.Action):
    page = cl.user_session.get("table_page") or 1
    cl.user_session.set("table_page", max(1, page - 1))
    await render_table_page()

@cl.action_callback("table_next")
async def on_table_next(action: cl.Action):
    df = cl.user_session.get("stable_df")
    if df is None or len(df) == 0:
        await cl.Message(content="No table cached. Run list_stable first.").send()
        return
    page = cl.user_session.get("table_page") or 1
    cl.user_session.set("table_page", page + 1)
    await render_table_page()

@cl.on_message
async def on_message(message: cl.Message):
    text = message.content.strip()

    # gate: refinement follow-up (only when it is truly a refinement answer)
    if cl.user_session.get("pending_refinement", False):
        if is_refinement_intent(text):
            await handle_refinement_followup(text, MCP_NAME)
            return
        else:
            cl.user_session.set("pending_refinement", False)

    # normal main flow
    params = await step_parse(text)
    action = getattr(params, "action", None) or "list_stable"

    # ✅ contextual refinement: 只说“含Sb”等时，默认筛上一轮 stable_df
    if action == "filter_by_elements" and (params.elements_include or params.element_group):
        hist = require_history_df()
        if hist is not None and len(hist) > 0:
            await handle_filter_by_elements_not_mention_stable(params, input_df=hist)
            return

    # ✅ electrochemical combo only when NO specific formula(s)
    if (
        action == "list_stable"
        and (params.elements_include or params.element_group)
        and (not getattr(params, "formula", None))
        and (not getattr(params, "formulas", None))
    ):
        await handle_list_stable_and_filter_elements(text, params, MCP_NAME)
        return

    # ✅ thermo combo
    if action == "thermodynamic_stable" and params.elements_include:
        stable_df = await handle_thermodynamic_action(text, params, return_df=True, silent=True)
        await handle_filter_by_elements_not_mention_stable(params, input_df=stable_df)
        return

    if action == "thermodynamic_stable":
        await handle_thermodynamic_action(text, params)

    elif action == "is_thermo_stable":
        await handle_is_thermo_stable_pretty(text, params)

    elif action == "count_metal_oxides":
        await handle_count_metal_oxides(text, params)

    elif action == "list_stable":
        await handle_list_stable(text, params, MCP_NAME)

    elif action == "filter_by_elements":
        await handle_filter_by_elements_not_mention_stable(params)

    else:
        await cl.Message(content=f"Unknown action: {action}").send()

        
