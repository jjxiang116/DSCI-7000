"""项目唯一命令行入口。"""

from .pipeline import dispatch


def main() -> int:
    """项目唯一入口：运行完整流程或将参数转交给对应业务阶段。"""
    return dispatch()
