import re
import pandas as pd
from cases import DEF

LABELS={
"candidate_id":"原行情候选唯一编号","version":"行业分类制度段或中证主题","level":"0主题，1/2/3申万层级","code":"六位指数代码（保留前导零）","name":"指数名称",
"date":"交易日期（北京时间）","episode_id":"原研究的归并行情编号","parent_candidate_id":"原研究父候选编号","frequency_group":"主行情、内部短行情或近重复异口径",
"path_label":"前项的路径形态分组","start_date":"上涨候选起点收盘日期","end_date":"上涨候选终点收盘日期","duration":"两端间交易日数",
"methods":"原识别方法，以竖线分隔","family_count":"识别方法族数","confirmed_method_count":"已确认的识别方法数","count_representative":"前项计数代表标记",
"nested":"前项嵌套标记","total_return":"上涨段指数收益率","relative_return":"相对市场财富倍数减一","left_boundary":"前项左边界标记",
"coverage_status":"前项中信个股旁证覆盖状态","up_share":"前项固定可比中信样本全段上涨股占比","top5_positive_contribution_share":"前项中信旁证的前五正贡献份额",
"daily_leader_change_share":"前项中信旁证的相邻可比日领涨变更占比","child_count":"前项对应的同版下级指数数","child_up_share":"前项可比下级指数上涨占比",
"first_cross":"各识别规则最早越线日","first_confirmation":"各规则最早确认日","left":"扩窗首日所在系列的零基行号","start":"上涨起点零基行号",
"end":"上涨终点零基行号","right":"扩窗末日零基行号","window_start":"扩窗首日","window_end":"扩窗末日","before_days":"可见前窗交易日数","after_days":"可见后窗交易日数",
"eps_speed_21":"上涨段EPS变化 ×21/持续交易日（元/股）","price_speed_21":"上涨段对数收益 ×21/持续交易日","eps_n_start":"起点有效EPS公司数","eps_n_end":"终点有效EPS公司数",
"forecast_n_end":"终点有效券商EPS预测的公司数","error_n_end":"终点有效事后EPS配对的公司数","fixed_eps_n":"两端共同在册且EPS有效的公司数",
"fixed_eps_change":"固定共同在册成员各自EPS变化的中位数（元/股）","strict_eps_change":"两端均满足供应商入库约束的成员EPS中位数之差（元/股）",
"gap_log":"指数对数收益减EPS对数变动，两端EPS>0.1元","pre63_return":"起点前63日指数收益","pre63_eps":"起点较前63日EPS差（元/股）",
"open_test":"上涨段终点仍有未收复的3%回撤，0或1","first_recovery":"段内首次从3%回撤收复原高点的日期",
"worst5":"终点后63日中最小完整5日累计指数收益","worst5_date":"该最差5日收益区间末日，若并列取最早","trough_date":"终点及后126日最低收盘首日",
"stable_date":"低点后首个达到收缩条件的20日窗口末日","stable_lag":"低点至该窗口末日的交易日数","eps_peak_first":"扩窗EPS最高值首次出现日",
"eps_peak_last":"扩窗EPS最高值最后出现日","price_peak":"扩窗价格最高值首次出现日","peak_lag_min":"EPS首个最高日至价格最后最高日的差（交易日）",
"peak_lag_max":"EPS最后最高日至价格首个最高日的差（交易日）","filing_member_days":"上涨段（起点后至终点）在册公司首次公布当期财报的成员日计数",
"price_rise_date":"从扩窗首日到上涨终点首次上涨5%的价格日期","eps_rise_date":"同一段中EPS首次上升0.02元的日期",
"forecast_rise_date":"同一段且同一目标年度中预测EPS首次上升0.02元日期","price_drop_date":"从上涨终点到扩窗末日价格首次下跌10%的日期",
"eps_drop_date":"从上涨终点到扩窗末日EPS首次下降0.02元的日期","rise_lag":"上行阈值的EPS日期减价格日期（交易日）","drop_lag":"下行阈值的EPS日期减价格日期（交易日）",
"valid_return":"当前与前一交易日收盘连续，布尔值","price":"本版指数路径（本版首日=100）","market":"同期申万A指路径（本版首日=100）",
"amount_x":"指数当日成交额相对过去60日中位数（倍），至少20日","members":"当日在册公司数","roster_live":"该日采用的名册是否在本日以前入库（0/1）",
"filing_live":"严格入库日期下可用EPS公司数 / 在册数（未加名册入库约束）","eps":"成员近四季近似基本EPS中位数（元/股）","annual_eps":"成员最近年报基本EPS中位数（元/股）",
"revenue_yoy":"成员本年累计营业收入同比中位数（比例）","profit_yoy":"成员累计归母净利润同比对称变化中位数","cash_assets":"经营现金净流量TTM / 期末资产中位数",
"capex_assets":"购建长期资产现金支出TTM / 期末资产中位数","assets_yoy":"成员总资产同比中位数","eps_strict":"按入库约束的近四季近似基本EPS中位数（元/股）",
"forecast":"当年最新券商预测EPS的成员中位数（元/股）","revision":"相同券商/公司/目标年净利预测对称修正，中位数","error":"事后券商EPS预测减首次基本EPS（元/股）",
"relative_eps_error":"事后券商预测与首次基本EPS的对称误差","guidance_error":"事后公司归母净利预告中点相对实际值的对称误差",
"up":"相对当日参考前收上涨的有效成员占比","board":"收盘涨停占有效上限报价成员的比例","downboard":"收盘跌停占有效下限报价成员的比例",
"multi5":"近5日收盘至少2次涨停占五日限价可核成员的比例","streak":"成员连续收盘涨停最大天数","max_streak":"成员最高连板高度（天，与streak一致）",
"multi_count":"五日内至少两次收盘涨停的成员数","filers":"前一市场收盘日期至本交易日前新见首次财报的在册成员数"
}
def meaning(k):
    if k in LABELS:return LABELS[k]
    if k in DEF:return DEF[k]+"；1出现，0未出现，缺失不可判断"
    if k.startswith("n_"):return meaning(k[2:])+"的有效公司数（应用最小覆盖要求之前）"
    if k.startswith("tests_"):return "段内回撤至少"+k.split("_")[1]+"%后再收复原收盘高点的次数"
    m=re.fullmatch(r"post(\d+)_(return|eps|low|excess|capex)",k)
    if m:return "上涨终点后"+m[1]+"个交易日，"+{"return":"指数累计收益率","eps":"EPS中位数相对终点的差（元/股）","low":"窗内最低收盘相对上涨终点的收益率（含终点）","excess":"相对申万A指的财富倍数减一","capex":"资本开支/资产相对上涨终点之差"}[m[2]]
    for suf,label in [("_change","，终点减起点"),("_start","，上涨段起点"),("_end","，上涨段终点")]:
        if k.endswith(suf):return meaning(k[:-len(suf)])+label
    raise KeyError(k)
def write_fields(tab):
    import pyarrow.parquet as pq
    rows=[]
    for name in ["cases","daily"]:
        for col in pq.ParquetFile(tab/(name+".parquet")).schema_arrow:
            rows.append({"table":name,"field":col.name,"dtype":str(col.type),"definition":meaning(col.name)})
    pd.DataFrame(rows).to_csv(tab/"fields.csv",index=False)

