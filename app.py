import os, json, hashlib
from pathlib import Path
import streamlit as st
from core import ROOT, chat, predict, connection, GENRES, GENRE_PRESETS, CREATIVE_CLASSIFIER_KIND, assess_scores, generate_chapter, build_chapter_prompt, text_length, configured_api_key, generate_outline, should_revise, build_revision_prompt, calibration_info, library_records, group_library_records, build_work_export_package, safe_export_name
st.set_page_config(page_title='小说创作助手', page_icon='✍️', layout='wide')
st.title('小说创作助手')
st.caption('构思故事 · 生成候选 · 本地模型分析 · 作者编辑定稿')
pending=st.session_state.pop('pending_restore',None)
if pending:
    for field in ['genre','title','premise','style','outline','chapter','target','previous','opinion']:
        if field in pending: st.session_state[field]=pending[field]
    # `outline` is the widget's single source of truth. Keep the legacy copy
    # only for old session-state compatibility; generation never reads it.
    if 'outline' in pending: st.session_state['edited_outline']=pending['outline']
    if 'opinion' in pending: st.session_state['opinion_draft']=pending['opinion']
    st.session_state.pop('candidates',None)
    st.session_state.pop('outline_context',None)
    st.session_state.preset_genre=st.session_state.get('genre',GENRES[0])
    st.success('创作依据已载入，请切换到创作台，修改本章目标后继续创作。')

st.session_state.setdefault('genre',GENRES[0])
st.session_state.setdefault('preset_genre',st.session_state.genre)
for field,value in GENRE_PRESETS[st.session_state.genre].items():
    st.session_state.setdefault(field,value)

# One-time migration for an already-open session that still contains the
# untouched old campus example. Never overwrite any author-edited field.
if st.session_state.get('preset_version', 1) < 2:
    legacy_campus={
        'title':'没有记录的日记',
        'premise':'大一新生沈知微参加图书馆读书会，和室友许蔓发起一本共写日记，记录成绩单与活动报道之外的校园生活。两人因是否公开一篇谈论社团落选的日记产生分歧，在课程、宿舍与社团合作中学会表达、尊重与承担。',
        'style':'克制温暖，贴近校园日常，以同伴关系和自我成长推进，人物动机合理',
        'chapter':'第一章：加入读书会，与室友发起共写日记，因公开范围产生第一次分歧',
    }
    if (st.session_state.genre=='校园'
            and all(st.session_state.get(field)==value for field,value in legacy_campus.items())):
        for field,value in GENRE_PRESETS['校园'].items():
            st.session_state[field]=value
    st.session_state.preset_version=2

def sync_genre_defaults():
    previous=GENRE_PRESETS[st.session_state.preset_genre]
    current=GENRE_PRESETS[st.session_state.genre]
    # Only replace untouched example fields; retain authored or restored content.
    for field,value in current.items():
        if st.session_state.get(field)==previous[field]:
            st.session_state[field]=value
    st.session_state.preset_genre=st.session_state.genre

# API credentials belong only to the backend. Remove any widget/session value
# left by older UI versions and never send the configured key to the browser.
st.session_state.pop('api_key',None)

with st.sidebar:
    genre=st.selectbox('题材',GENRES,key='genre',on_change=sync_genre_defaults)
    title=st.text_input('作品名',key='title')
    premise=st.text_area('创作设定',key='premise')
    style=st.text_input('风格与约束',key='style')
    key=configured_api_key()
    model=st.text_input('API 模型名称','LongCat-2.5',key='api_model')
    if not key:
        st.warning('后端大模型连接尚未配置，请联系管理员。')
context=f'作品：{title}\n题材：{genre}\n设定：{premise}\n风格：{style}'
valid=bool(key.strip() and model.strip() and title.strip() and premise.strip())
write, library, experiment=st.tabs(['创作台','作品库','模型实验'])
with write:
    if st.button('生成人物卡和五章大纲',disabled=not valid,key='generate_outline'):
        try:
            with st.spinner('正在生成…'):
                result=generate_outline(key,model,context,genre=genre)
                st.session_state.outline=result
                # Retain this key for sessions created by older app versions.
                # It is deliberately not used as the generation input.
                st.session_state.edited_outline=result
                st.session_state.outline_context=context
        except Exception as e: st.error(str(e))
    if st.session_state.get('outline_context') not in (None,context):
        st.warning('创作设定已变化，请检查或重新生成人物卡与大纲。')
    # Keep all inputs used by chapter generation in one form. Streamlit then
    # submits the text area and the generation action in the same event, so a
    # just-edited outline cannot be replaced by a value from an earlier rerun.
    with st.form(key='chapter_generation_form', border=False):
        outline=st.text_area(
            '人物卡与大纲（生成章节时以此处当前编辑稿为准）',
            key='outline', height=220,
        )
        chapter=st.text_input('本章目标',key='chapter')
        target=st.select_slider('章节目标字数',options=[1000,1500,2000,3000,4000,5000],value=1500,key='target')
        st.caption('按非空白字符统计（含标点）。每个候选分别达到目标，篇幅越长生成越久；不足时最多自动补写两次。')
        previous=st.text_area('前文摘要（续写时填写）',height=80,key='previous')
        link_col,threshold_col,round_col=st.columns([1.3,1,0.8])
        with link_col:
            auto_revise=st.checkbox('小模型联动修订（不达标自动反馈重写）',value=True,key='auto_revise')
        with threshold_col:
            revision_threshold=st.slider('目标题材校准概率阈值',min_value=0.35,max_value=0.80,value=0.50,step=0.05,key='revision_threshold')
        with round_col:
            revision_rounds=st.selectbox('最多修订轮数',[1,2],index=0,key='revision_rounds')
        st.caption('候选生成后由小模型输出校准概率；最高倾向不是目标题材或目标题材校准概率低于阈值时，把诊断与题材规则反馈给大模型定向重写，仅在目标题材概率提升时采用修订稿。')
        submit_candidates=st.form_submit_button(
            '生成三个候选并分析',
            type='primary',
            disabled=not valid or not chapter.strip(),
            key='generate_candidates',
        )
    st.markdown('**创作意见**')
    st.caption('在独立视窗中补充本章的情节、人物表现、节奏或其他创作方向。')
    if st.button('打开创作意见视窗',key='open_opinion_dialog'):
        st.session_state.opinion_dialog_open=True
    opinion=st.session_state.get('opinion','')
    st.caption('当前意见：'+(opinion if opinion.strip() else '尚未填写'))
    @st.dialog('创作意见',dismissible=False)
    def edit_opinion():
        st.text_area('生成候选时遵循的创作意见',key='opinion_draft',height=180,
                     placeholder='例如：让主角通过一次具体行动面对本章冲突，写出她与同伴关系的变化。')
        save_col,cancel_col=st.columns(2)
        if save_col.button('保存创作意见',type='primary',key='save_opinion'):
            st.session_state.opinion=st.session_state.get('opinion_draft','')
            st.session_state.opinion_dialog_open=False
            st.rerun()
        if cancel_col.button('取消',key='cancel_opinion'):
            st.session_state.opinion_dialog_open=False
            st.rerun()
    if st.session_state.get('opinion_dialog_open'):
        edit_opinion()
    signature=hashlib.sha256((context+outline+chapter+previous+opinion+str(target)).encode()).hexdigest()
    if submit_candidates:
        candidates=[]
        progress=st.progress(0)
        for i,approach in enumerate(['用人物对话推进','用具体行动推进','用场景细节和冲突推进']):
            try:
                with st.spinner(f'正在生成方案 {i+1}/3…'):
                    prompt=build_chapter_prompt(context,outline,previous,opinion,chapter,approach,genre=genre)
                    body,notice=generate_chapter(key,model,prompt,target)
                    if notice: st.warning(notice)
                    try:
                        scores,kind=predict(body, model_kind=CREATIVE_CLASSIFIER_KIND)
                    except Exception as e:
                        scores,kind=None,'分类不可用：'+str(e)
                    initial_body,initial_scores,initial_kind=body,scores,kind
                    revisions=[]
                    if auto_revise and scores:
                        for round_no in range(1,int(revision_rounds)+1):
                            if not should_revise(scores,genre,revision_threshold):
                                break
                            try:
                                revision_prompt=build_revision_prompt(prompt,body,scores,genre)
                                revised,rev_notice=generate_chapter(key,model,revision_prompt,target)
                                new_scores,new_kind=predict(revised, model_kind=CREATIVE_CLASSIFIER_KIND)
                            except Exception as e:
                                revisions.append({'round':round_no,'accepted':False,'error':str(e)})
                                break
                            improved=bool(new_scores and new_scores.get(genre,0.0)>scores.get(genre,0.0)+1e-9)
                            revisions.append({'round':round_no,'before':dict(scores),
                                              'after':dict(new_scores) if new_scores else None,
                                              'accepted':improved})
                            if improved:
                                body,scores,kind=revised,new_scores,new_kind
                                if rev_notice: st.info(f'方案 {i+1} 修订稿补写：{rev_notice}')
                            if not improved or not should_revise(scores,genre,revision_threshold):
                                break
                    candidates.append({'body':body,'scores':scores,'kind':kind,'number':i+1,
                                       'initial_body':initial_body,'initial_scores':initial_scores,
                                       'initial_kind':initial_kind,'revisions':revisions})
            except Exception as e: st.error(f'方案 {i+1} 生成失败：{e}；其他已成功方案仍可使用。')
            progress.progress((i+1)/3)
        if candidates:
            st.session_state.candidates=candidates
            st.session_state.candidate_context=signature
            st.session_state.generation=st.session_state.get('generation',0)+1
    candidates=st.session_state.get('candidates',[])
    stale=bool(candidates and st.session_state.get('candidate_context')!=signature)
    if stale: st.warning('下方候选来自先前设定；请重新生成，或确认后再保存。')
    if candidates:
        st.info('候选保留生成顺序。分数为小模型校准概率（T=1，3-seed ECE≈0.13），接近的分数不作优劣排序。')
        selected=st.selectbox('选择候选',range(len(candidates)),format_func=lambda i:f"方案 {candidates[i]['number']}")
        chosen=candidates[selected]
        revisions=chosen.get('revisions') or []
        if revisions and chosen.get('initial_scores'):
            st.caption(f"小模型联动修订：目标题材校准概率 {chosen['initial_scores'].get(genre,0.0):.3f} → {chosen['scores'].get(genre,0.0):.3f}")
            with st.expander('查看联动修订记录与初稿'):
                for item in revisions:
                    before=(item.get('before') or {}).get(genre)
                    after=(item.get('after') or {}).get(genre)
                    if item.get('error'):
                        st.write(f"第 {item['round']} 轮：修订失败（{item['error']}）")
                    else:
                        st.write(f"第 {item['round']} 轮：目标题材校准概率 {before:.3f} → {after:.3f}，{'采用修订稿' if item.get('accepted') else '未提升，保留原稿'}")
                st.markdown('**初稿**')
                st.write(chosen.get('initial_body') or chosen['body'])
        editor_key=f"draft_{st.session_state.get('generation',0)}_{selected}"
        drafts=st.session_state.setdefault('saved_drafts',{})
        if editor_key not in st.session_state: st.session_state[editor_key]=drafts.get(editor_key,chosen['body'])
        def remember_draft():
            st.session_state.saved_drafts[editor_key]=st.session_state[editor_key]
        body=st.text_area('人工编辑正文',key=editor_key,height=300,on_change=remember_draft)
        st.caption(f'当前正文：{text_length(body)}字（非空白字符，含标点）；当前目标：{target}字。')
        st.caption('以下分析针对当前编辑后的正文，使用真实小说训练模型（领域适配混合训练，输出为校准概率）。')
        if st.button('分析当前正文'):
            try:
                scores,kind=predict(body, model_kind=CREATIVE_CLASSIFIER_KIND)
                assessment=assess_scores(scores,genre)
                st.write(kind+'：'+assessment['note']+'；目标题材「'+genre+'」校准概率 '+f"{assessment['target_score']:.3f}")
                st.bar_chart(scores)
                st.caption('不明确阈值（最高校准概率<0.45 或前两名分差<0.10）为界面提示规则。')
            except Exception as e: st.error(str(e))
        if chosen['scores']:
            assessment=assess_scores(chosen['scores'],genre)
            st.caption('生成时校准评估：'+assessment['note']+f"；目标题材校准概率 {assessment['target_score']:.3f}")
        else: st.warning(chosen['kind'])
        confirmed=st.checkbox('确认将先前设定的候选保存到当前作品',value=False) if stale else True
        if st.button('保存章节',disabled=not body.strip() or not confirmed):
            with connection() as db:
                linkage={'classifier':CREATIVE_CLASSIFIER_KIND,'calibration':calibration_info(CREATIVE_CLASSIFIER_KIND),
                         'generated_scores':chosen.get('scores'),'initial_scores':chosen.get('initial_scores'),
                         'revision_rounds':len(revisions),'revisions':[{k:v for k,v in item.items() if k in ('round','before','after','accepted')} for item in revisions]}
                metadata={'genre':genre,'title':title,'premise':premise,'style':style,'outline':outline,'chapter':chapter,'target':target,'previous':previous,'opinion':opinion,'linkage':linkage}
                db.execute('INSERT INTO chapters(title,body,metadata) VALUES(?,?,?)',(title+' / '+chapter,body,json.dumps(metadata,ensure_ascii=False)))
            st.success('已保存')
        st.download_button('导出正文',body,file_name='chapter.txt')
with library:
    if st.session_state.pop('chapter_deleted', False):
        st.success('章节已删除。')
    if st.session_state.pop('chapter_updated', False):
        st.success('章节已更新。')
    with connection() as db:
        rows=db.execute('SELECT id,title,body,metadata FROM chapters ORDER BY id DESC').fetchall()
    records=library_records(rows)
    if not rows:
        st.info('作品库暂无章节。')
    batch_groups={title:items for title,items in group_library_records(records).items() if len(items)>1}
    if batch_groups:
        st.subheader('按作品批量导出')
        st.caption('同一作品名合并检查章节号：连续且不重复的章节按顺序拼成一个 TXT，断开的章节分别保存；每个作品下载一个 ZIP。')
        for work_title,items in batch_groups.items():
            package,entries=build_work_export_package(work_title,items)
            with st.expander(f'{work_title}：{len(items)} 条章节记录',expanded=True):
                for entry in entries:
                    st.caption(entry['description']+' → '+entry['filename'])
                numbers=[item['chapter_number'] for item in items if item['chapter_number'] is not None]
                if len(numbers)!=len(set(numbers)) or any(item['chapter_number'] is None for item in items):
                    st.warning('重复或未识别章节号的记录会各自单独导出，不会猜测顺序或与相邻章节拼接。')
                export_key=hashlib.sha1(work_title.encode('utf-8')).hexdigest()
                st.download_button(
                    f'批量下载《{work_title}》（{len(entries)} 个 TXT）',
                    data=package,
                    file_name=safe_export_name(work_title)+'_批量导出.zip',
                    mime='application/zip',
                    key='batch_export_'+export_key,
                )
        st.divider()
    for record in records:
        chapter_id,name,body,metadata=record['id'],record['name'],record['body'],record['metadata']
        with st.expander(name):
            editing = st.session_state.get('editing_chapter_id') == chapter_id
            if editing:
                st.caption('编辑保存的章节内容与创作依据；创作意见不会随本次编辑保留。')
                edit_name=st.text_input('章节显示标题',value=name,key=f'edit_name_{chapter_id}')
                edit_work_title=st.text_input('作品名',value=metadata.get('title',''),key=f'edit_work_title_{chapter_id}')
                saved_genre=metadata.get('genre') if metadata.get('genre') in GENRES else GENRES[0]
                edit_genre=st.selectbox('题材',GENRES,index=GENRES.index(saved_genre),key=f'edit_genre_{chapter_id}')
                edit_body=st.text_area('小说内容',value=body,key=f'edit_body_{chapter_id}',height=320)
                edit_premise=st.text_area('创作设定',value=metadata.get('premise',''),key=f'edit_premise_{chapter_id}',height=100)
                edit_style=st.text_input('风格与约束',value=metadata.get('style',''),key=f'edit_style_{chapter_id}')
                edit_outline=st.text_area('任务卡与大纲',value=metadata.get('outline',''),key=f'edit_outline_{chapter_id}',height=240)
                edit_chapter=st.text_input('本章目标',value=metadata.get('chapter',''),key=f'edit_chapter_{chapter_id}')
                try: saved_target=int(metadata.get('target',1500))
                except (TypeError,ValueError): saved_target=1500
                edit_target=st.number_input('章节目标字数',min_value=1000,max_value=5000,step=100,value=max(1000,min(5000,saved_target)),key=f'edit_target_{chapter_id}')
                edit_previous=st.text_area('前文摘要',value=metadata.get('previous',''),key=f'edit_previous_{chapter_id}',height=100)
                save_col,cancel_col=st.columns(2)
                if save_col.button('保存章节修改',type='primary',key=f'save_edit_{chapter_id}',disabled=not edit_body.strip()):
                    updated_metadata={k:v for k,v in metadata.items() if k != 'opinion'}
                    updated_metadata.update({'genre':edit_genre,'title':edit_work_title.strip(),'premise':edit_premise,'style':edit_style,'outline':edit_outline,'chapter':edit_chapter,'target':int(edit_target),'previous':edit_previous})
                    with connection() as db:
                        db.execute('UPDATE chapters SET title=?,body=?,metadata=? WHERE id=?',(edit_name.strip() or name,edit_body,json.dumps(updated_metadata,ensure_ascii=False),chapter_id))
                    for key_name in ('edit_name','edit_work_title','edit_genre','edit_body','edit_premise','edit_style','edit_outline','edit_chapter','edit_target','edit_previous'):
                        st.session_state.pop(f'{key_name}_{chapter_id}',None)
                    st.session_state.editing_chapter_id=None
                    st.session_state.chapter_updated=True
                    st.rerun()
                if cancel_col.button('取消编辑',key=f'cancel_edit_{chapter_id}'):
                    for key_name in ('edit_name','edit_work_title','edit_genre','edit_body','edit_premise','edit_style','edit_outline','edit_chapter','edit_target','edit_previous'):
                        st.session_state.pop(f'{key_name}_{chapter_id}',None)
                    st.session_state.editing_chapter_id=None
                    st.rerun()
            else:
                st.write(body)
                if metadata:
                    st.markdown('**保存时的人物卡与大纲**')
                    st.write(metadata.get('outline') or '保存时未填写大纲。')
                    st.markdown('**创作设定与约束**')
                    st.write(metadata.get('premise',''))
                    st.write(metadata.get('style',''))
                    if st.button('编辑章节',key=f'edit_{chapter_id}'):
                        st.session_state.editing_chapter_id=chapter_id
                        st.rerun()
                    if st.button('载入继续创作',key=f'restore_{chapter_id}'):
                        st.session_state.pending_restore={**metadata,'previous':metadata.get('previous','')+'\n\n上一章正文（续写依据）：\n'+body}
                        st.rerun()
                    package=f"# {name}\n\n## 人物卡与大纲\n{metadata.get('outline','')}\n\n## 创作设定\n{metadata.get('premise','')}\n\n## 风格与约束\n{metadata.get('style','')}\n\n## 正文\n{body}"
                    st.download_button('导出正文与创作依据',package,file_name=f'chapter_{chapter_id}_full.md',key=f'full_{chapter_id}')
                else:
                    st.caption('旧记录没有保存创作依据，无法恢复当时大纲。')
                    if st.button('编辑章节',key=f'edit_{chapter_id}'):
                        st.session_state.editing_chapter_id=chapter_id
                        st.rerun()
            st.download_button('导出章节',body,file_name=f'chapter_{chapter_id}.txt',key=f'export_{chapter_id}')
            confirm=st.checkbox('确认删除此章节（无法撤销）',key=f'delete_confirm_{chapter_id}')
            if st.button('删除章节',key=f'delete_{chapter_id}',disabled=not confirm):
                with connection() as db:
                    db.execute('DELETE FROM chapters WHERE id=?',(chapter_id,))
                st.session_state.chapter_deleted=True
                st.rerun()
with experiment:
    classifier_models={
        '领域适配校准模型':CREATIVE_CLASSIFIER_KIND,
        '真实小说训练候选模型':'rbt3_genre',
    }
    classifier_name=st.selectbox('题材分类模型',list(classifier_models),key='experiment_classifier')
    classifier_kind=classifier_models[classifier_name]
    experiment_calibration=calibration_info(classifier_kind)
    if classifier_kind == CREATIVE_CLASSIFIER_KIND:
        st.info('领域适配模型由三个随机种子的 RBT3 等权组成，加入校园悬疑、校园日常和多场景仙侠难例，并进行全文分段训练。固定验收：新边界 16/20、原真实小说 60/68、原生成章节 38/44、大模型留出首稿 14/16；输出 T=1 校准概率。')
    else:
        st.info('该候选模型用四题材真实小说片段训练；作品隔离测试准确率为 0.457，作品级准确率为 2/4。测试集每类只有一部作品，结果仅供探索，不能当成可靠的章节判定率。')
    st.caption(f"当前显示：{experiment_calibration['label']}（T={experiment_calibration['temperature']:.2f}）；图表显示分块 softmax 平均值，长文本会用重叠窗口分析全文。")
    licensed_split=ROOT/'reports'/'licensed_dataset_split.json'
    if licensed_split.exists():
        st.subheader('公版小说作品级划分')
        try: st.json(json.loads(licensed_split.read_text(encoding='utf-8-sig')))
        except (ValueError,OSError): st.warning('公版语料划分报告无法读取。')
    for p in (ROOT/'reports').glob('*metrics.json'):
        st.subheader(p.stem)
        try: st.json(json.loads(p.read_text(encoding='utf-8-sig')))
        except (ValueError,OSError): st.warning('指标文件无法读取：'+p.name)
    text=st.text_area('独立测试文本')
    if st.button('识别题材',disabled=not text.strip()):
        try:
            scores,kind=predict(text,model_kind=classifier_kind)
            assessment=assess_scores(scores,genre)
            st.write(f"{kind}：模型倾向 {assessment['label']}；{genre}校准概率 {assessment['target_score']:.3f}")
            st.bar_chart(scores)
        except Exception as e: st.error(str(e))





