"""Render the reader, overview article and evidence dictionary from computed tables."""
from html import escape
from pathlib import Path
import json
import numpy as np
import pandas as pd
import orjson
from markdown_it import MarkdownIt
from atlas import pack
from cases import STAGES, DEF
from panel import HERE, KEY

TITLE="索罗斯繁荣／萧条模型在 A 股市场中的实证实验"
BOOK="https://catalogimages.wiley.com/images/db/pdf/9780471445494.excerpt.pdf"
PREV="https://hongrz.me/media/reports/fc21a248-f135-4bd6-8273-8f52381017f9/2c8391c5dde8c6d1eb29bf8b/Report.html"
SRC="../../src/"+HERE.name+"/"
def pc(x):return "—" if pd.isna(x) else f"{100*x:.1f}%"
def num(x):return f"{int(x):,}"
def frac(s):return f"{num(s.hit)} / {num(s.valid)}（{pc(s.share)}）"

def tb(labels,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+escape(str(i))+'</th>' for i in labels)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+escape(str(a))+'</td>' for a in row)+'</tr>' for row in rows)+'</tbody></table></div>'

def render(private,out):
    catalog,files=pack(private,out)
    tab=out/"tables"
    v=json.loads((tab/"coverage.json").read_text()); c=pd.read_parquet(tab/"cases.parquet")
    signals=pd.read_csv(tab/"phenomena.csv"); main=signals.loc[(signals.dimension=="口径")&signals.group.eq("主行情")].set_index("stage")
    allf=signals.loc[(signals.dimension=="口径")&signals.group.eq("全部候选")].set_index("stage")
    non=signals.loc[(signals.dimension=="口径")&signals.group.eq("扩窗不重叠")].set_index("stage")
    assoc=pd.read_csv(tab/"forward_associations.csv")
    revision=pd.read_csv(tab/"revision_returns.csv")
    full=assoc[assoc.scope=="全部"].set_index("measure")
    valid=c.eps_change.notna();flat=c.eps_change.eq(0); nofile=flat&c.filing_member_days.eq(0)
    facts=json.loads((HERE/"facts.json").read_text(encoding="utf-8"))
    lead=c.rise_lag.dropna()
    eps_up=(c.eps_change>0).sum(); eps_down=(c.eps_change<0).sum()
    summary=(f"2005年1月4日至2026年8月20日，沿用前项研究的{num(len(c))}个上涨候选，"
             f"逐段观察股价、成员公司每股收益、券商盈利预测、成交和涨跌停，并在行情前后保留实际市场路径。")
    md=f"""# {TITLE}

{summary}

## 上涨期间，盈利曲线怎样变化

在起终点都能观察近四季基本 EPS 的 {num(valid.sum())} 段中，成员中位 EPS 上升 {num(eps_up)} 段，下降 {num(eps_down)} 段，持平 {num(flat.sum())} 段。持平的行情中有 {num(nofile.sum())} 段在区间内没有成员首次披露财报的记录。读短行情时，可以同时查看报告到达数、固定成分比较和未拼接的年报 EPS。

## 回撤、预期和兑现

在能完整观察终点后 63 个交易日的 {num(allf.loc['G'].valid)} 段中，{num(allf.loc['G'].hit)} 段至少出现过一次五日累计下跌 10% 或以上。缩至前项认定的主行情，这两项为 {num(main.loc['G'].valid)} 和 {num(main.loc['G'].hit)}。原目录按上涨筛选，识别方法可能需要峰后回撤确认；这些比例只描述这套历史行情。

在终点有有效同财年预测兑现对照的 {num(allf.loc['EF'].valid)} 段中，{num(allf.loc['EF'].hit)} 段的成员 EPS 预测误差中位数为正。券商记录覆盖固定抽取的证券样本，财报、业绩预告、研究机构意见和最近多板交易分别保留各自分母。

## 价格在先，经营活动在后

取一级行业每个自然季末的在册公司，将此前63日相对价格变化与下一季新发生的经营活动进行横截面秩比较。随后单季营收同比的季度平均相关为 {full.loc['revenue_single_next','mean_rho']:.3f}，购建长期资产支出相对期初资产的对应值为 {full.loc['capex_next','mean_rho']:.3f}。这组时序统计与定增、可转债等合同和决议的直接事实分别列示。

[打开完整实验与逐行情图册](Report.html)

[索罗斯英文原著，第 55–57 页]({BOOK}#page=7) · [前项行业上涨行情图册]({PREV})
"""
    (out/"Report.md").write_text(md,encoding="utf-8")
    readme=HERE/"Methods.md";methods=MarkdownIt("commonmark",{"html":False}).render(readme.read_text(encoding="utf-8").split("\n",1)[1])
    stagebar="".join(f'<li><strong>{s}</strong><div class="track"><b style="width:{main.loc[s,"share"]*100:.6f}%"></b></div><span>{num(main.loc[s,"hit"])} / {num(main.loc[s,"valid"])} · {pc(main.loc[s,"share"])}</span></li>' for s in STAGES)
    stages=tb(["原图","此处实际测量的条件","全部候选，出现 / 有效","主行情，出现 / 有效","不重叠主行情，出现 / 有效"],[[k,DEF[k],frac(allf.loc[k]),frac(main.loc[k]),frac(non.loc[k])] for k in STAGES])
    distributions=tb(["分类版本","候选","起终点EPS可比","严格入库口径可比","终点券商预测有效","事后EPS误差有效","段后63日完整"],
       [[name,num(len(g)),num(g.eps_change.count()),num(g.strict_eps_change.count()),num(g.forecast_end.count()),num(g.error_end.count()),num(g.post63_return.count())] for name,g in c.groupby("version")])
    aslabels={"eps_single_next":"单季基本EPS同比差","revenue_single_next":"单季营收同比","ocf_next":"单季经营现金净流量 / 期初资产","capex_next":"单季资本开支 / 期初资产"}
    association=tb(["前63日行业分组","下一季度观测","季数","行业季数","平均秩相关","四季区块95%区间"],
        [[r.scope,aslabels[r.measure],r.quarters,num(r.industry_quarters),f"{r.mean_rho:+.3f}",f"[{r.lo95:+.3f}, {r.hi95:+.3f}]"] for r in assoc.itertuples()])
    revtab=tb(["机构预测修正","相对收益窗口","有效事件","中位数","四分位区间"],[[r.direction,{"pre5":"反应日前5日","day1":"反应日","post5":"反应日及随后共5日","post20":"反应日及随后共20日"}[r.window],num(r.valid),pc(r.median),pc(r.p25)+" 至 "+pc(r.p75)] for r in revision[revision.period=="全期"].itertuples()])
    times=tb(["指标","有效段","10%分位","中位","90%分位"],[[label,num(c[k].count()),fmtq(c[k],.1,units),fmtq(c[k],.5,units),fmtq(c[k],.9,units)] for k,label,units in [
      ("total_return","上涨段指数收益","%"),("eps_change","上涨段EPS中位数之差","元"),("fixed_eps_change","固定成员EPS差中位数","元"),
      ("gap_log","价格与EPS对数变动差",""),("rise_lag","两者上行首次越阈日差，EPS减价格","日"),("drop_lag","两者下行首次越阈日差，EPS减价格","日"),
      ("post63_return","终点后63日指数收益","%"),("post126_low","终点后126日最低收盘相对终点","%")]])
    links=pd.read_csv(tab/"fact_links.csv");factitems=[]
    for f in facts:
        ids=links.loc[links.fact_id.eq(f["id"]),"candidate_id"]
        choices=c.loc[c.candidate_id.isin(ids)&c.frequency_group.eq("主行情")].copy()
        choices["inside"]=choices.start_date.le(f["published"])&choices.end_date.ge(f["published"])
        choices["theme"]=choices.level.eq(0)
        choices=choices.sort_values(["inside","theme","level","duration","candidate_id"],ascending=[False,False,True,False,True])
        link=f'<a href="#case={choices.iloc[0].candidate_id}">查看同期行情</a>' if len(choices) else ''
        factitems.append(f'<li><time>{f["published"]} 披露 · 事件 {f["event"]}</time><br><strong>{f["issuer"]} · {f["kind"]}</strong><p>{f["fact"]} <a href="{escape(f["url"])}">{escape(f["locator"])}</a>　{link}</p></li>')
    # Deterministic examples with different observed outcomes.
    mains=c[c.frequency_group.eq("主行情") & c.eps_change.notna() & c.forecast_end.notna()]
    def pick(sample):
        sample=sample.sort_values(["duration","candidate_id"])
        return sample.iloc[len(sample)//2] if len(sample) else mains.iloc[0]
    examples=[]
    for label,g in [("光伏 · 盈利上升",mains[(mains.code=="931151")&(mains.eps_change>0)]),("创新药 · 盈利下降",mains[(mains.code=="931152")&(mains.eps_change<0)]),
                    ("五日急跌",mains[mains.G.eq(1)]),("完整观察期内无五日急跌",mains[mains.G.eq(0)]),
                    ("涨价期间EPS持平",mains[mains.eps_change.eq(0)])]:
        row=pick(g);examples.append(f'<a href="#case={row.candidate_id}">{label} · {row.start_date}</a>')
    datalinks=[("逐行情全字段（Parquet）","tables/cases.parquet"),("逐指数交易日全字段（Parquet）","tables/daily.parquet"),
       ("字段与单位","tables/fields.csv"),("各层级现象计数","tables/phenomena.csv"),("指标分布","tables/distributions.csv"),
       ("两两组合","tables/cooccurrence.csv"),("阈值与样本敏感性","tables/sensitivity.csv"),("研报与公司预告配对汇总","tables/expectation_pairs.csv"),
       ("研报修正前后相对收益","tables/revision_returns.csv"),("季末对照观测","tables/calendar_controls.csv"),
       ("逐季秩相关","tables/quarter_correlations.csv"),("跨季关联及区间","tables/forward_associations.csv"),
       ("历史事实登记表","tables/facts.csv"),("事实与候选多对多关系","tables/fact_links.csv"),("输入版本指纹","tables/input_versions.json"),
       ("样本与分母","tables/coverage.json"),("计算核查记录","tables/quality.json"),("图册完整性清单","tables/atlas_manifest.json"),("逐指数数据文件","assets/index.html"),("复算代码与输入说明",SRC+"README.md")]
    downloads='<ul>'+''.join(f'<li><a href="{loc}">{lab}</a></li>' for lab,loc in datalinks)+'</ul>'
    tpl=(HERE/"reader.html").read_text(encoding="utf-8")
    repl={"TITLE":TITLE,"SUMMARY":summary,"CSS":(HERE/"reader.css").read_text(encoding="utf-8"),"INTRO":md.split("## 上涨期间，盈利曲线怎样变化\n\n")[1].split("\n\n")[0],
          "DISTRIBUTIONS":distributions,"TIMES":times,"BARS":stagebar,"STAGES":stages,"ASSOCIATION":association,"REVISIONS":revtab,
          "FACTS_HTML":''.join(factitems),"EXAMPLES":''.join(examples),"METHOD":methods,"DOWNLOADS":downloads,"BOOK":BOOK,"PREVIOUS":PREV,
          "SCRIPT":"const CAT="+json.dumps(catalog,ensure_ascii=False)+";const DEFS="+json.dumps(DEF,ensure_ascii=False)+";const FACTS="+json.dumps(facts,ensure_ascii=False)+";\n"+(HERE/"reader.js").read_text(encoding="utf-8"),
          "COUNT":num(len(c)),"EPS":num(v["eps"]),"MATURE":num(v["errors"]),
          "FILING":num(v["filings"]),"ISSUERS":num(v["issuers"]),"PAIRS":num(v["broker_mature"]),"BROKER":num(v["broker_records"]),
          "GUIDE":num(v["guidance_pairs"]),"HIT":num(v["guidance_inside"]),"G":frac(allf.loc["G"]),"GH":frac(allf.loc["GH"]),
          "MAIN":num(v["main"]),"NON":num(v["nonoverlap"]),"PRE":num(v["no_pre"]),"POST":num(v["no_post"])}
    for k,val in repl.items():tpl=tpl.replace("{{"+k+"}}",str(val))
    assert "{{" not in tpl
    (out/"Report.html").write_text(tpl,encoding="utf-8")
    from fieldbook import write_fields
    write_fields(tab)
    return files

def fmtq(series,q,unit):
    v=series.quantile(q)
    return pc(v) if unit=="%" else f"{v:.3f}"+unit if unit!="日" else f"{v:.0f}日"

