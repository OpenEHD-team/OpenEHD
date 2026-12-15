import hashlib
import io
import json
from pathlib import Path
import streamlit as st
from PIL import Image
from pipeline import HallucinationPipeline
from settings import ROOT, load_settings, normalize_case
from ui_theme import theme, hero, heading, show_result

st.set_page_config(page_title='多模态幻觉检测工作台',page_icon='◈',layout='wide')
theme()
@st.cache_resource
def get_pipeline(config_json):
    return HallucinationPipeline(json.loads(config_json))

settings=load_settings()
with st.sidebar:
    st.markdown('### ◈ HALLUCINATION LAB')
    st.caption('多模态可信评估 · 研究工作台')
    st.divider()
    mode=st.radio('工作模式',['单条检测','批量检测'])
    st.divider()
    st.caption('FAC · 事实证据\n\nLRA · 逻辑检查\n\nHRA · 风险融合')
hero()
if mode=='批量检测':
    from batch_ui import render_batch
    render_batch(settings,get_pipeline)
    st.stop()
cases_path=ROOT/'demo_cases.json'
try:cases=json.loads(cases_path.read_text(encoding='utf-8'))
except Exception as exc:st.error(f'案例读取失败：{exc}');st.stop()
if not cases:st.error('demo_cases.json 为空');st.stop()
with st.sidebar:
    index=st.selectbox('示例案例',range(len(cases)),format_func=lambda i:str(cases[i].get('id',i)))
case=dict(cases[index])
left,right=st.columns([1,1.15],gap='large')
with left:
    heading('01 / INPUT STUDIO','输入与视觉证据')
    with st.container(border=True):
        path=st.text_input('服务器图片路径',case.get('image_path',''))
        uploaded=st.file_uploader('或上传图片',type=['png','jpg','jpeg','webp'])
        case['image_path']=path
        if uploaded is not None:
            content=uploaded.getvalue()
            try:
                with Image.open(io.BytesIO(content)) as check:check.verify()
                folder=ROOT/'outputs/uploads';folder.mkdir(parents=True,exist_ok=True)
                saved=folder/(hashlib.sha256(content).hexdigest()+Path(uploaded.name).suffix.lower())
                if not saved.exists():saved.write_bytes(content)
                case['image_path']=str(saved)
            except Exception as exc:st.error(f'图片无效：{exc}');st.stop()
        case['question']=st.text_area('问题',case.get('question',''),height=85)
        case['answer']=st.text_area('待检测回答',case.get('answer',case.get('candidate_answer','')),height=145)
        case.pop('candidate_answer',None)
        try:
            normalized=normalize_case(case,settings)
            with Image.open(normalized['image_path']) as img:st.image(img.copy(),use_container_width=True)
        except Exception as exc:st.warning(str(exc))
with right:
    heading('02 / EVALUATION','智能体协作检测')
    key=hashlib.sha256(json.dumps([case,settings],sort_keys=True).encode()).hexdigest()
    with st.container(border=True):
        if st.button('✦ 开始检测',type='primary',use_container_width=True):
            try:
                with st.spinner('正在验证视觉证据与回答逻辑…'):
                    result=get_pipeline(json.dumps(settings,sort_keys=True)).run(case)
                st.session_state['evaluation']=(key,result)
            except Exception as exc:st.error(f'{type(exc).__name__}: {exc}')
        stored=st.session_state.get('evaluation')
        if stored and stored[0]==key:show_result(stored[1])
        else:
            if stored:st.info('输入已改变，请重新检测以获得匹配结果。')
            st.markdown('<div class="empty-result">◈<b>让每一项判断都有依据</b>上传图片并填写回答，开始查看事实证据、逻辑片段与融合风险。</div>',unsafe_allow_html=True)
