"""Presentation layer; uses the existing dataset adapter and batch engine."""
import hashlib
import json
from pathlib import Path
import streamlit as st
from dataset_adapter import load_dataset
from batch_detection import run_batch, result_row
from settings import ROOT
from ui_theme import heading


def render_batch(settings,get_pipeline):
    heading('BATCH WORKSPACE','批量检测')
    left,right=st.columns([1,1.7],gap='large')
    with left:
        with st.container(border=True):
            st.subheader('数据与任务配置')
            server_path=st.text_input('服务器数据集路径','')
            uploaded=st.file_uploader('或上传回答文件',type=['xlsx','csv','json','jsonl'])
            images=st.text_input('替换图片目录（可选）',help='留空保留原路径；指定目录中的图片文件名必须唯一。')
            output=st.text_input('输出目录',str(ROOT/'outputs/haloquest_detection'))
            with st.expander('字段映射与续跑设置'):
                id_field=st.text_input('样本编号字段','sample_id')
                image_field=st.text_input('图片路径字段','image_path')
                question_field=st.text_input('问题字段','question')
                answer_field=st.text_input('待检测回答字段','model_answer')
                resume=st.checkbox('继续已有批次',value=True)
                retry=st.checkbox('重试失败记录',value=False,disabled=not resume)
            a,b=st.columns(2)
            validate=a.button('检查数据',use_container_width=True)
            start=b.button('✦ 开始检测',type='primary',use_container_width=True)
    # Key prevents old task results from appearing beneath changed configuration.
    signature=hashlib.sha256(json.dumps([server_path,hashlib.sha256(uploaded.getvalue()).hexdigest() if uploaded else None,images,output,id_field,image_field,question_field,answer_field,settings],sort_keys=True).encode()).hexdigest()
    with right:
        if validate or start:
            try:
                if uploaded:
                    content=uploaded.getvalue();folder=ROOT/'outputs/uploads';folder.mkdir(parents=True,exist_ok=True)
                    path=folder/(hashlib.sha256(content).hexdigest()+Path(uploaded.name).suffix.lower())
                    path.write_bytes(content)
                else:path=Path(server_path).expanduser()
                with st.spinner('正在检查记录与图片…'):
                    entries=load_dataset(path,images,answer_field,image_field,question_field,id_field)
                st.session_state['batch_preview']=(signature,entries)
                if start and entries:
                    bar,status=st.progress(0.0),st.empty()
                    def update(index,total,record):
                        bar.progress(min(1.0,max(0.0,index/total)) if total else 0.0)
                        label='完成' if record.get('status')=='ok' else '未完整完成'
                        status.info(f"{index}/{total} · ID {record.get('sample_id')} · {label}")
                        if record.get('status')!='ok':
                            status.warning(f"{index}/{total} · ID {record.get('sample_id')} · {record.get('error') or label}")
                    records=run_batch(entries,settings,output,lambda config:get_pipeline(json.dumps(config,sort_keys=True)),resume=resume,retry_failed=retry and resume,progress=update)
                    out=Path(output).expanduser().resolve()
                    downloads={name:(out/name).read_bytes() for name in ('predictions.csv','results.json') if (out/name).is_file()}
                    st.session_state['batch_results']=(signature,records,downloads,str(out))
                elif start:st.warning('数据集为空，没有启动检测。')
            except Exception as exc:
                st.error(f'{type(exc).__name__}: {exc}')
                if 'locked' in str(exc).lower():st.info('输出目录被占用。确认旧批次已停止后，换一个新的输出目录再开始。')
        preview=st.session_state.get('batch_preview')
        if preview and preview[0]==signature:
            entries=preview[1];errors=[{'行号':e['row_number'],'原因':e['error']} for e in entries if e.get('error')]
            a,b,c=st.columns(3);a.metric('总记录',len(entries));b.metric('有效记录',len(entries)-len(errors));c.metric('无效记录',len(errors))
            with st.expander('数据预览',expanded=True):
                st.dataframe([{'ID':e['case']['id'],'问题':e['case']['question'],'待检测回答':e['case']['answer']} for e in entries if e.get('case')][:5],use_container_width=True)
            if errors:
                st.warning('无效记录保留为错误，不会提交给模型。')
                with st.expander('数据检查错误'):st.dataframe(errors,use_container_width=True)
        saved=st.session_state.get('batch_results')
        if saved and saved[0]==signature:
            _,records,downloads,out=saved
            st.subheader('检测结果')
            complete=sum(r.get('status')=='ok' for r in records)
            a,b,c=st.columns(3);a.metric('已返回',len(records));b.metric('完整完成',complete);c.metric('未完整完成',len(records)-complete)
            filter_value=st.radio('显示范围',['全部','完整完成','未完整完成'],horizontal=True)
            visible=[r for r in records if filter_value=='全部' or ((r.get('status')=='ok')==(filter_value=='完整完成'))]
            names={'sample_id':'样本 ID','status':'状态','fac_score':'FAC 支持分数','fac_verdict':'FAC 判断','fac_types':'幻觉类型','risk_score':'融合风险分数','hra_result':'HRA 判断'}
            rows=[]
            for record in visible:
                row=result_row(record)
                rows.append({**{label:row.get(key) for key,label in names.items()},'失败原因':record.get('error') or ''})
            st.dataframe(rows,use_container_width=True)
            st.caption('空分数表示无法评分；风险分数不是经过校准的幻觉概率。')
            a,b=st.columns(2)
            if 'predictions.csv' in downloads:a.download_button('↓ 下载结果 CSV',downloads['predictions.csv'],file_name='predictions.csv',mime='text/csv',use_container_width=True)
            if 'results.json' in downloads:b.download_button('↓ 下载完整 JSON',downloads['results.json'],file_name='results.json',mime='application/json',use_container_width=True)
            with st.expander('查看失败记录与模块详情'):
                failures=[r for r in records if r.get('status')!='ok']
                if failures:
                    choice=st.selectbox('失败样本',range(len(failures)),format_func=lambda i:str(failures[i].get('sample_id',i)))
                    st.json(failures[choice])
                else:st.success('本批次没有未完成记录。')
            st.caption('保存位置：'+out)
        elif not preview or preview[0]!=signature:
            st.markdown('<div class="empty-result">↗<b>从单条验证到批量评测</b>配置数据来源，检查图片与字段后开始检测。<br>进度、失败原因和结果下载将在这里展示。</div>',unsafe_allow_html=True)
