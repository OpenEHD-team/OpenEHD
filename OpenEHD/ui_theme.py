import html
import math
import streamlit as st


def theme():
    st.markdown('''<style>
    .stApp {background:radial-gradient(ellipse at 95% 0%,#e4e4ff 0%,transparent 40%),#f3f6fc;color:#172440}
    .block-container{max-width:1480px;padding-top:2rem;padding-bottom:3rem}
    [data-testid="stSidebar"]{background:linear-gradient(160deg,#101d38,#243357);color:#edf1ff}
    [data-testid="stSidebar"] label,[data-testid="stSidebar"] p,[data-testid="stSidebar"] h3{color:#edf1ff!important}
    [data-testid="stSidebar"] input{color:#172440}
    .hero{position:relative;overflow:hidden;background:linear-gradient(115deg,#14264c,#384da0 63%,#7757cb);border-radius:24px;padding:32px 36px;margin-bottom:24px;box-shadow:0 16px 40px #2e438523;color:white}
    .hero:after{content:"";position:absolute;width:280px;height:280px;border:44px solid #ffffff0a;border-radius:50%;right:24px;top:-115px;pointer-events:none}
    .eyebrow{font-size:11px;font-weight:700;letter-spacing:3px;color:#bbcafa;margin-bottom:10px}
    .hero h1{font-size:32px!important;color:white!important;margin:0!important;padding:0!important;letter-spacing:1px}
    .hero p{color:#d9e2ff;margin:12px 0 22px;font-size:14px}
    .pill{display:inline-block;padding:7px 13px;margin-right:8px;border:1px solid #ffffff30;background:#ffffff10;border-radius:30px;font-size:12px}
    .section-label{font-size:11px;color:#7b89a2;letter-spacing:2px;margin-top:6px}
    .section-title{font-size:23px;font-weight:750;color:#1c2c4b;margin:5px 0 16px}
    .agent{border-radius:18px;padding:20px 22px;border:1px solid #e2e8f4;min-height:125px;margin-bottom:20px;box-shadow:0 7px 20px #24345c05}
    .agent b{font-size:18px}.agent p{font-size:13px;margin:8px 0 0;color:#52627e}
    .fac{background:linear-gradient(125deg,#ecfaf8,#fff);border-top:3px solid #24b8a4}.lra{background:linear-gradient(125deg,#f1edff,#fff);border-top:3px solid #9670e5}.hra{background:linear-gradient(125deg,#fff3e4,#fff);border-top:3px solid #eeaa50}
    [data-testid="stVerticalBlockBorderWrapper"]>div{background:#ffffffc9;border-radius:18px!important;border-color:#e0e6f1!important;box-shadow:0 7px 24px #24345c05}
    [data-testid="stMetric"]{background:white;border:1px solid #e2e8f4;border-radius:16px;padding:17px 21px;border-bottom:3px solid #8c9be8}
    [data-testid="stMetricLabel"]{color:#71809b}[data-testid="stMetricValue"]{color:#273d78;font-weight:750}
    .stButton button[kind="primary"]{background:linear-gradient(100deg,#3b62d9,#8055ca);border:0;box-shadow:0 5px 15px #526bd32b}
    .stButton button,.stDownloadButton button{border-radius:10px;min-height:42px}
    .stTextInput input,.stTextArea textarea{border-radius:10px;background:#f8faff;color:#172440}
    [data-testid="stExpander"]{background:#ffffffb5;border-radius:14px;border-color:#e0e6f1}
    .empty-result{text-align:center;padding:50px 22px;color:#7886a2;background:linear-gradient(145deg,#f0f3ff,#f9fbff);border-radius:18px;border:1px dashed #c8d1ed}
    .empty-result b{display:block;font-size:21px;color:#384c7b;margin:14px 0}
    .answer-box{padding:18px 20px;background:#f5f2ff;border-left:3px solid #9670e5;border-radius:10px;white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.9}
    @media(max-width:700px){.hero{padding:24px}.hero h1{font-size:25px!important}.block-container{padding:1rem}}
    </style>''', unsafe_allow_html=True)


def hero():
    st.markdown('''<div class="hero"><div class="eyebrow">MULTIMODAL INTELLIGENCE · RESEARCH WORKSPACE</div><h1>多模态幻觉检测工作台</h1><p>从视觉证据到逻辑判断，呈现多智能体协作验证的完整过程</p><span class="pill">◈ 对比学习</span><span class="pill">◉ 多智能体协作</span><span class="pill">↗ 单条 / 批量评测</span></div>''', unsafe_allow_html=True)
    cols = st.columns(3)
    for col, cls, title, desc in zip(cols, ('fac','lra','hra'), ('01 / FAC · 事实验证','02 / LRA · 逻辑检查','03 / HRA · 风险融合'), ('检查回答与图像证据的支持关系','呈现逻辑判断与可疑回答片段','融合检测特征，输出最终风险分数')):
        col.markdown(f'<div class="agent {cls}"><b>{title}</b><p>{desc}</p></div>',unsafe_allow_html=True)


def heading(kicker, title):
    st.markdown(f'<div class="section-label">{html.escape(kicker)}</div><div class="section-title">{html.escape(title)}</div>',unsafe_allow_html=True)


def score_value(value):
    try:
        score = float(value)
        return score if math.isfinite(score) and 0 <= score <= 1 else None
    except (ValueError, TypeError):
        return None


def show_result(result):
    from modules.sentence_localization_ui import render_localization # SENTENCE_LOCALIZATION_V1
    render_localization(result)
    fact, logic, hra = (result.get(k) or {} for k in ('fact','logic','hra'))
    score = score_value(hra.get('risk_score'))
    threshold = score_value(hra.get('threshold'))
    if hra.get('status') == 'ok' and score is not None and threshold is not None:
        (st.error if score >= threshold else st.success)('检测到幻觉风险' if score >= threshold else '未检测到幻觉风险')
        a,b=st.columns([2,1]);a.metric('融合风险分数',f'{score:.4f}');b.metric('判断阈值',f'{threshold:.3f}')
        st.progress(score)
        st.caption('风险分数未经概率校准，不代表幻觉发生概率。')
    elif hra.get('status') == 'disabled':
        st.info('HRA 未启用，请在 demo_config.json 中配置 hra_model_path。')
    else:
        st.warning('暂无法给出融合判断：'+str(hra.get('error') or hra.get('reason') or '评分或阈值无效'))
    t1,t2,t3=st.tabs(['◈ FAC 事实证据','◉ LRA 逻辑与片段','↗ HRA 融合详情'])
    with t1:
        if fact.get('status') == 'ok':
            support=score_value(fact.get('fact_score'))
            if support is not None: st.metric('相对支持分数',f'{support:.4f}');st.progress(support)
            st.write('判断：',fact.get('verdict','未提供'))
            st.write('类型：',fact.get('predicted_types',fact.get('predicted_type','未确定')))
            st.write(fact.get('reason','未提供说明'))
            if fact.get('explanation_warning'): st.warning(fact['explanation_warning'])
        else: st.error(str(fact.get('error') or 'FAC 未完成'))
    with t2:
        if logic.get('status') in ('ok','uncertain'):
            if logic.get('status')=='uncertain':st.warning('逻辑判断不确定，请结合采样详情查看。')
            st.write(logic.get('reason',''))
            tagged=logic.get('tagged_answer')
            if tagged:
                safe=html.escape(str(tagged)).replace('&lt;hallucination&gt;','<mark style="background:#ffe0e7;color:#9f244b;padding:2px 3px">').replace('&lt;/hallucination&gt;','</mark>')
                st.markdown('<div class="answer-box">'+safe+'</div>',unsafe_allow_html=True)
            else:st.info('未返回片段标注，不能据此认定没有幻觉片段。')
            if logic.get('sampling') is not None:
                with st.expander('查看采样详情'): st.json(logic['sampling'])
        else:st.error(str(logic.get('error') or 'LRA 未完成'))
    with t3:
        st.write('状态：',hra.get('status','未提供'))
        st.write('融合判断：',hra.get('result','暂不可用'))
        if hra.get('features') is not None:st.json(hra['features'])
        with st.expander('完整检测数据'):st.json(result)
    st.download_button('↓ 下载单条检测 JSON',json.dumps(result,ensure_ascii=False,indent=2),file_name='evaluation.json',mime='application/json')

import json
