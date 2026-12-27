"""强化学习课时与算例的共用构造方法。"""

from textwrap import dedent


def lesson(mode, title, question, summary, concepts, steps, observations, exercise, *,
           adapter, sources, examples=None):
    # 保留已有课时地址；实验对象由适配器决定，不能由旧地址推断。
    identifier = f"rl-{mode}"
    item = dict(id=identifier, experiment_id=identifier, adapter=adapter, runtime="browser",
                mode=mode, status="available", title=title, question=question, summary=summary,
                concepts=[dict(title=name, text=text, formula=formula) for name, text, formula in concepts],
                steps=steps, observations=observations, exercise=exercise, sources=sources)
    if examples:
        item["examples"] = examples
    return item


def example(index, title, code, note):
    """示例只说明公式与变量的对应关系，不参与仿真或训练。"""
    return dict(conceptIndex=index, title=title, code=dedent(code).strip(), note=note)
