"""Generate a deterministic demo SFT dataset: e-commerce support ticket triage.

The samples are rule-labelled silver data (no real customer data) used to
exercise the M5 training/evaluation pipeline end to end. Each sample asks the
model to return a compact JSON triage decision for a Chinese customer-service
ticket. Re-running the generator with the same seed reproduces the same file.

Usage::

    python -m training.build_demo_dataset --output data/demo_support_sft.jsonl --size 200
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

INTENTS: dict[str, dict[str, Any]] = {
    "退款退货": {
        "titles": [
            "申请退货退款",
            "商品不想要了能退吗",
            "退货流程咨询",
            "收到货想退货",
        ],
        "bodies": [
            "我 {days} 天前买的{product}，订单号 {order}，拆封后不太满意，想申请退货退款。",
            "订单 {order} 的{product}和描述不符，我要退货并退款，请问需要什么流程。",
            "刚收到{product}（订单 {order}），尺寸不合适，想走退货退款，麻烦处理一下。",
        ],
        "action": "核实订单与签收时间，符合条件则发起退货退款并告知寄回地址",
        "priority": "中",
    },
    "物流查询": {
        "titles": [
            "快递到哪了",
            "物流一直不更新",
            "催发货",
            "查一下物流信息",
        ],
        "bodies": [
            "订单 {order} 的{product}显示已发货，但物流 {days} 天没更新了，帮我查一下。",
            "我 {days} 天前拍的{product}还没发货，订单 {order}，能不能尽快安排？",
            "订单 {order} 的快递显示已签收，但我没收到{product}，麻烦核实物流。",
        ],
        "action": "查询承运商物流轨迹并联系仓库或快递核实，给客户明确时效",
        "priority": "中",
    },
    "发票开具": {
        "titles": [
            "需要开发票",
            "发票抬头开错了",
            "申请电子发票",
            "补开发票",
        ],
        "bodies": [
            "订单 {order} 的{product}需要开增值税普通发票，抬头是个人，麻烦尽快开具。",
            "订单 {order} 的发票抬头开错了，需要改成公司抬头，税号我稍后提供。",
            "上个月买的{product}（订单 {order}）没开发票，现在还能补开电子发票吗？",
        ],
        "action": "核对订单与开票信息，提交开票申请并把电子发票发送到客户邮箱",
        "priority": "中",
    },
    "账户问题": {
        "titles": [
            "登录不上账号",
            "收不到验证码",
            "账号被冻结了",
            "密码修改失败",
        ],
        "bodies": [
            "我的账号 {order} 显示被冻结了，登不上去，里面还有{product}的售后记录。",
            "登录账号时一直收不到验证码，手机号没换过，已经试了 {days} 次。",
            "账号密码忘了，找回时系统提示身份验证失败，没办法登录查看{product}订单。",
        ],
        "action": "核对账号归属并走身份验证流程，必要时升级人工专员处理审核",
        "priority": "中",
    },
    "商品咨询": {
        "titles": [
            "咨询商品参数",
            "尺码怎么选",
            "有没有库存",
            "型号是否兼容",
        ],
        "bodies": [
            "想买{product}，请问{param}是多少？和我的设备能兼容吗？",
            "{product}现在还有{param}的库存吗？下单后大概多久能发货？",
            "请问{product}的{param}怎么选？详情页写得不清楚，麻烦客服确认一下。",
        ],
        "action": "根据商品资料确认参数、库存与兼容性后回复客户，必要时推荐替代型号",
        "priority": "低",
    },
    "投诉建议": {
        "titles": [
            "投诉客服态度差",
            "商品体验太差要投诉",
            "对处理结果不满",
            "反馈一个建议",
        ],
        "bodies": [
            "订单 {order} 的售后处理拖了 {days} 天，之前的客服态度很差，我要投诉。",
            "买的{product}用了两天就出问题，客服还一直推脱，我对处理结果非常不满，准备投诉。",
            "建议你们把{product}的包装改一下，已经第二次收到外箱破损的{product}了。",
        ],
        "action": "向客户致歉并记录投诉或建议，转交主管跟进并在承诺时效内回访",
        "priority": "高",
    },
    "维修售后": {
        "titles": [
            "商品坏了要维修",
            "申请保修",
            "无法开机",
            "故障换新",
        ],
        "bodies": [
            "订单 {order} 的{product}用了 {days} 天就坏了，无法开机，还在保修期内吗？",
            "{product}使用中出现故障，我问一下能不能申请保修或者换新，订单 {order}。",
            "收到的{product}有异响，功能不正常，需要售后维修，订单号 {order}。",
        ],
        "action": "确认故障现象与保修状态，引导客户寄修或按政策换新并登记工单",
        "priority": "中",
    },
    "优惠活动": {
        "titles": [
            "优惠券用不了",
            "活动价格是多少",
            "满减和优惠券能叠加吗",
            "积分怎么用",
        ],
        "bodies": [
            "订单 {order} 结算时优惠券用不了，明明还在{param}活动期间，帮我看下原因。",
            "请问{product}现在参加满减活动吗？券后价是多少，能不能和积分一起用？",
            "我账户里有积分，想买{product}的时候抵扣，但是结算页没有显示，怎么办？",
        ],
        "action": "核对活动规则与订单优惠条件，说明原因并给出可用券或补偿方案",
        "priority": "低",
    },
}

HIGH_KEYWORDS = (
    "投诉",
    "差评",
    "曝光",
    "坏了",
    "故障",
    "无法开机",
    "冻结",
    "重复扣款",
    "拒收",
    "非常不满",
    "立刻",
    "紧急",
)
MEDIUM_KEYWORDS = ("退款", "退货", "换货", "维修", "发票", "催", "尽快", "保修")

SYSTEM_PROMPT = (
    "你是电商客服工单分诊助手。请阅读工单后只输出一个 JSON 对象，字段为："
    "intent（意图分类）、priority（高/中/低）、needs_human（是否需要人工专员，"
    "布尔值）、action（下一步处理动作）。不要输出 JSON 以外的内容。"
)


def _priority_for(intent: str, text: str) -> str:
    if any(keyword in text for keyword in HIGH_KEYWORDS):
        return "高"
    if intent == "优惠活动" or intent == "商品咨询":
        return "低"
    if any(keyword in text for keyword in MEDIUM_KEYWORDS):
        return "中"
    return INTENTS[intent]["priority"]


def build_samples(size: int = 200, seed: int = 42) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    products = [
        "蓝牙耳机",
        "机械键盘",
        "保温杯",
        "运动鞋",
        "显示器",
        "扫地机器人",
        "充电宝",
        "羽绒服",
    ]
    params = ["颜色", "尺码", "电池容量", "保修时长", "接口类型", "材质", "折扣力度"]
    intent_names = list(INTENTS)
    samples: list[dict[str, Any]] = []
    for index in range(size):
        intent = intent_names[index % len(intent_names)]
        spec = INTENTS[intent]
        title = rng.choice(spec["titles"])
        body_template = rng.choice(spec["bodies"])
        body = body_template.format(
            days=rng.randint(1, 30),
            product=rng.choice(products),
            order=f"DD{20260000 + index:08d}",
            param=rng.choice(params),
        )
        text = f"{title}。{body}"
        priority = _priority_for(intent, text)
        needs_human = priority == "高" or intent == "投诉建议"
        answer = json.dumps(
            {
                "intent": intent,
                "priority": priority,
                "needs_human": needs_human,
                "action": spec["action"],
            },
            ensure_ascii=False,
        )
        samples.append(
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"工单标题：{title}\n工单正文：{body}"},
                    {"role": "assistant", "content": answer},
                ]
            }
        )
    return samples


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the demo support-triage dataset")
    parser.add_argument("--output", default="data/demo_support_sft.jsonl")
    parser.add_argument("--size", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    samples = build_samples(size=args.size, seed=args.seed)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for sample in samples:
            handle.write(json.dumps(sample, ensure_ascii=False) + "\n")
    print(f"wrote {len(samples)} samples to {output}")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
