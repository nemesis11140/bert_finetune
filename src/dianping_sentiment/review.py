"""应用层拒判策略。只对明确的输入模式做预检，不修改模型及离线评估。"""
import re
import unicodedata

from .data import clean_text

REVIEW_THRESHOLD = 0.80

_LINK = re.compile(r"(?:https?://|www\.)[^\s，。！？]+", re.I)
_HAN = re.compile(r"[\u3400-\u9fff\U00020000-\U000323af]")
# 每个分句都要完整匹配。菜名允许自由文本，出现评价线索时交给模型。
_OPINION = re.compile(
    r"好|差|棒|赞|烂|坑|雷|糟|绝|值|贵|便宜|慢|快|难|香|臭|脏|干净|划算|"
    r"新鲜|实惠|一般|不错|可以|满意|喜欢|推荐|失望|投诉|无语|再也|居然|竟然|"
    r"拉肚子|腹泻|恶心|吐|后悔|生病|异物|虫|头发|发霉|过期|坏|腻|咸|淡|太|非常|特别|十分|很|真|挺|比较|有点|不|没|但是|不过|却|只|才|！|[👍👎😡🤮]"
)
_NUM = r"[0-9一二两三四五六七八九十百千几]+"
_STORE = r"(?:这家|那家|这间|那间|一家|本)?(?:店铺?|餐厅|饭店|馆子|餐馆|门店|小店|火锅店|烧烤店|咖啡店|面馆|快餐店|中餐厅|西餐厅|奶茶店)"
_TIME = r"(?:(?:今天|昨天|前天|明天|周末|上周|上次|刚刚|刚才|今晚|昨晚|中午|晚上|早上|下午)){0,2}"
_FACT = re.compile(
    rf"(?:我(?:们)?|{_NUM}个人)?{_TIME}(?:我(?:们)?)?(?:和朋友|跟朋友|和家人)?(?:一起)?"
    rf"(?:"
    rf"(?:去|来|到)(?:了|过)?(?:{_STORE}|这里|这儿|这家|那家)(?:吃(?:了)?(?:顿|个)?[早午晚]?饭|用餐|打卡|吃了火锅)?"
    rf"|(?:在(?:{_STORE}|这里|这家))?(?:吃了|点了|买了|喝了|要了|打包了)(?P<order>[\u3400-\u9fff0-9]{{1,18}})"
    rf"|(?:{_STORE})?(?:位于|开在|在)[\u3400-\u9fff0-9]{{1,18}}(?:楼|层|路|街|号|旁边|附近|对面|里面|门口|中心|商场)"
    rf"|(?:{_STORE})?(?:人均|消费|花了|一共|总共|价格是?){_NUM}(?:元|块钱?)?"
    rf"|(?:{_STORE})?(?:营业时间(?:是|为)?|每天)?(?:早上|上午|中午|下午|晚上)?{_NUM}(?:点半?|:\d\d)"
    rf"(?:(?:到|至|-)(?:早上|上午|下午|晚上)?{_NUM}(?:点半?|:\d\d))?(?:开门|营业|关门|打烊)?"
    rf"|(?:{_STORE})?(?:几点开门|几点关门|营业吗|在哪里|在哪儿|有停车场吗|可以预订吗)"
    rf"|(?:{_STORE})?(?:有|共有|一共|一共有){_NUM}(?:层楼?|张桌子|个座位|个包间|个位置)"
    rf"|(?:{_STORE})?(?:主营|主要经营|卖|是做)(?:火锅|中餐|西餐|川菜|烧烤|面食|快餐|咖啡|奶茶)(?:的)?"
    rf"|(?:{_STORE})?(?:地址|位置|营业时间|菜单|价格|菜品|服务|环境|味道|电话|停车场)"
    rf"|(?:这是|这里是)?(?:一家)?{_STORE}"
    r"|你好|您好|测试|打卡|路过|暂无评价|无评价|无评论|没有评价|没有评论|未填写评价"
    r"|(?:是)?(?:晴天|雨天|阴天)|天气(?:晴朗|晴|多云)|下雨了|(?:是)?星期[一二三四五六日天]"
    r")"
)


def precheck(text: str) -> str | None:
    normalized = unicodedata.normalize("NFKC", clean_text(text))
    content = _LINK.sub("", normalized)
    if not any(c.isalpha() and not c.isnumeric() for c in content):
        return "invalid"
    if not _HAN.search(content):
        return "unsupported"
    clauses = re.split(r"[,。.!?;，、！？；]+", re.sub(r"\s+", "", content))
    for clause in filter(None, clauses):
        match = _FACT.fullmatch(clause)
        if not match or (match["order"] and _OPINION.search(match["order"])):
            return None
    return "unclear"


REASONS = {
    "invalid": "请输入评论文字，不能仅包含数字、符号、表情或链接",
    "unsupported": "当前仅支持中文评论，请人工复核",
    "unclear": "未检测到明显情感倾向，请补充具体感受或人工复核",
    "low_confidence": "模型对正负面的判断把握不足，建议人工复核",
}


def decision(status=None, prediction=None):
    if prediction is not None and prediction.confidence < REVIEW_THRESHOLD:
        status = "low_confidence"
    item = prediction.to_dict() if prediction is not None else {
        "confidence": None, "probs": None, "original_token_count": None,
        "max_tokens": None, "truncated": False,
    }
    if status:
        item.update(label="无效" if status == "invalid" else "待复核", label_id=None)
    item.update(status=status or "classified", needs_review=status not in (None, "invalid"),
                reason=REASONS.get(status))
    return item
