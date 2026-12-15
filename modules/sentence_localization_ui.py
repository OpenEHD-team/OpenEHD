"""Optional Streamlit display. Every source character is escaped before HTML rendering."""
import html

def render_localization(result):
    import streamlit as st
    loc=result.get('localization') or {}
    if loc.get('status') in (None,'disabled'):return
    with st.expander('逐句证据核验与幻觉片段定位',expanded=True):
        if loc.get('status')=='error':st.error(loc.get('error','定位失败'));return
        summary=loc.get('summary',{})
        st.write(f"已核验 {summary.get('evaluated_sentences',0)}/{summary.get('total_sentences',0)} 句；定位 {summary.get('localized_spans',0)} 个片段")
        if loc.get('status')!='ok':st.warning('存在不确定、未核验或定位失败的句子，不能将无高亮理解为没有幻觉。')
        case=result.get('input') or {};answer=case.get('answer',case.get('candidate_answer',''))
        parts=[];pos=0
        for span in loc.get('spans',[]):
            start,end=span['start'],span['end']
            if not 0<=pos<=start<end<=len(answer) or answer[start:end]!=span['text']:
                st.error('原文与定位结果不匹配，请重新检测。');return
            parts.extend([html.escape(answer[pos:start]),'<mark style="background:#ffe0e7;color:#96234c">'+html.escape(answer[start:end])+'</mark>']);pos=end
        parts.append(html.escape(answer[pos:]))
        st.markdown('<div style="white-space:pre-wrap;line-height:1.8">'+''.join(parts)+'</div>',unsafe_allow_html=True)
        names={'supported':'证据支持','contradicted':'证据矛盾/推理错误','uncertain':'证据不足/待复核',None:'未核验'}
        st.dataframe([{'句子编号':r['sentence_id'],'原文':r['text'],'核验状态':r['status'],
                       '判断':names[r.get('verdict')],'定位状态':r['annotation_status'],
                       '依据':r.get('reason','')} for r in loc.get('sentences',[])],use_container_width=True)
        st.caption('字符位置匹配由程序验证；内容判断是否正确仍需独立标注评估。')
