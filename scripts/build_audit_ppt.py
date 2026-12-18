"""Build the revised lab presentation from the reviewed summaries."""
from pathlib import Path
import collections.abc
import csv
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches as I, Pt

root=Path(__file__).resolve().parents[1]
audit=root/'reports/h20_audit'
local=root/'reports/local_audit'
deck=Presentation()
deck.slide_width,deck.slide_height=I(13.333),I(7.5)
ink,teal,blue,muted,light,white,red='122E40','007668','245590','486578','E9F2F3','FFFFFF','AB4329'
rgb=RGBColor.from_string
def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f,delimiter='\t'))

def box(x,y,w,h,c,round_dot=False):
    shape=s.shapes.add_shape(MSO_SHAPE.OVAL if round_dot else MSO_SHAPE.RECTANGLE,I(x),I(y),I(w),I(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb=rgb(c)
    shape.line.fill.background()
    shape.shadow.inherit=False

def words(x,y,w,h,t,size=17,color=ink,bold=False,align='left'):
    tf=s.shapes.add_textbox(I(x),I(y),I(w),I(h)).text_frame
    tf.word_wrap=False
    tf.auto_size=None
    tf.margin_top=tf.margin_bottom=tf.margin_left=tf.margin_right=0
    tf.vertical_anchor=MSO_ANCHOR.MIDDLE
    p=tf.paragraphs[0]
    p.alignment={'left':PP_ALIGN.LEFT,'right':PP_ALIGN.RIGHT,'center':PP_ALIGN.CENTER}[align]
    p.space_after=p.space_before=0
    r=p.add_run()
    r.text=str(t)
    r.font.name='PingFang SC'
    r.font.size=Pt(size)
    r.font.bold=bold
    r.font.color.rgb=rgb(color)

def page(section,title,subtitle,src,note):
    global s
    s=deck.slides.add_slide(deck.slide_layouts[6])
    box(.66,.45,.35,.06,teal)
    words(1.14,.30,9,.34,'ABRefine-RNA    /    '+section,13,teal,True)
    words(10.6,.30,2.05,.34,'2026.12.18',12,muted,False,'right')
    words(.67,.77,12.1,.61,title,30,ink,True)
    words(.67,1.51,12.05,.45,subtitle,17,muted)
    box(.66,6.78,12,.014,'B6CCCC')
    words(.67,6.90,11.5,.3,src,11,muted)
    words(12.04,6.88,.58,.34,f'{len(deck.slides):02}',13,teal,True,'right')
    s.notes_slide.notes_text_frame.text=note+'\n数据来源见 '+src+'。'

def table(data,widths,y=2.23,height=3.25,size=17):
    t=s.shapes.add_table(len(data),len(widths),I(.66),I(y),I(12),I(height)).table
    for j,v in enumerate(widths):
        t.columns[j].width=I(12*v/sum(widths))
    for i,rr in enumerate(data):
        t.rows[i].height=I(height/len(data))
        for j,item in enumerate(rr):
            cell=t.cell(i,j)
            cell.fill.solid()
            cell.fill.fore_color.rgb=rgb(ink if i==0 else (light if i%2 else 'F6F9FA'))
            cell.margin_left=cell.margin_right=I(.12)
            cell.margin_top=cell.margin_bottom=0
            cell.vertical_anchor=MSO_ANCHOR.MIDDLE
            cell.text_frame.word_wrap=False
            p=cell.text_frame.paragraphs[0]
            p.alignment=PP_ALIGN.LEFT if j==0 else PP_ALIGN.CENTER
            p.space_before=p.space_after=0
            r=p.add_run()
            r.text=str(item)
            r.font.name='PingFang SC'
            r.font.size=Pt(size-1 if i==0 else size)
            r.font.bold=i==0 or j==0
            r.font.color.rgb=rgb(white if i==0 else ink if j==0 else teal if j==1 else ink)

def take(t):
    box(.67,5.97,.065,.43,teal)
    words(.92,5.87,11.8,.61,t,18,teal,True)

def points(data):
    for i,(tag,t,detail) in enumerate(data):
        y=2.25+i*1.17
        words(.67,y,2.23,.44,tag,18,teal,True)
        words(3.0,y,9.6,.44,t,19,ink,True)
        words(3.0,y+.49,9.6,.39,detail,15,muted)
        if i<2:box(.67,y+1.01,11.98,.012,'DAE6E8')

pure='abrefine_2step'
hybrid='abrefine_1step_openmm'
om='raw_openmm'
methods=['input',om,pure,hybrid]
names=['原始输入','直接 OpenMM','纯神经两步','一步 + OpenMM']
results=audit/'rescore'
sens=sorted([r for r in rows(results/'paired.tsv') if r['model'] in (pure,hybrid) and r['control']==om],
            key=lambda r:(r['model']!=pure,r['scope']!='all'))
paired=[r for r in sens if r['subset']=='test67' and r['metric']=='lddt']
scores={(r['pid'],r['method']):r for r in rows(results/'test_scores.tsv')}
means={r['method']:r for r in rows(results/'test_summary.tsv')}
primary={(r['model'],r['metric']):r for r in rows(results/'primary.tsv')}
def pval(x):
    return f'{float(x):.3g}' if float(x)>=.001 else '<0.001'

page('实验复核','RNA 结构精修能否超越直接做 OpenMM 松弛？',
     '67 个测试靶标按已知编号重评，保留立体检查。主模型沿用第 6 轮已有结构，第 8 轮尚未推理。',
     'reports/h20_audit/rescore/test_summary.tsv     ·     reports/h20_audit/rescore/primary.tsv',
     '原始输入为 Protenix 排名第一的预测。纯神经两步连续修正两次。混合方案先做一步神经精修，再调用相同力场。lDDT 衡量局部距离一致性，越高越好。下表用未取整分数计算胜负和未校正的双侧精确 Wilcoxon 检验。')
data=[['方法','平均 lDDT','相对直接松弛','双侧 p','胜 / 平 / 负']]
for name,m in zip(names,methods):
    r=primary.get((m,'lddt'))
    data.append([name,f"{float(means[m]['lddt']):.5f}"]+(
        [f"{float(r['improvement']):+.5f}",f"{float(r['p']):.3g}",' / '.join(r[k] for k in ('wins','ties','losses'))]
        if r else ['对照' if m==om else '—','—','—']))
table(data,[3.3,2.2,2.5,1.8,2.4])
take('混合方案的 lDDT 小幅提升。纯神经两步与直接松弛的差异未达显著。')

page('Phase 0–4    /    选模','按残基编号重评后，第 8 轮的验证集综合分最高',
     '69 个靶标均使用已有的单步输出。综合分为平均 lDDT 加上 0.05 倍的平均 C3′ RMSD 降幅。',
     'reports/h20_audit/rescore/val_summary.tsv     ·     val_top_two.tsv     ·     stereo_pairs.tsv',
     '旧参数下第 6 轮最高。新版按编号匹配，五轮的排名不受历史取整精度影响。第 8 轮对第 6 轮为 34 胜、35 负，平均差的 95% 区间为 −0.00183 至 +0.00392。比较是在看到排名后进行的。10 轮处理 64,706 次样本，训练索引包含 151,220 个候选构象。')
val=rows(results/'val_summary.tsv')[1:]
order=sorted(val,key=lambda r:float(r['selection']),reverse=True)
table([['轮次','平均 lDDT','C3′ 降幅（Å）','综合分','名次']]+
      [[str(int(r['method'][2:])),f"{float(r['lddt']):.6f}",f"{float(r['c3_improvement']):.6f}",
        f"{float(r['selection']):.6f}",order.index(r)+1] for r in val],
      [1.8,2.6,3.1,2.7,1.8],height=3.35)
take('第 8 轮比第 6 轮高 0.000843，差异未达显著（p = 0.730）。测试结果仍来自原权重。')

page('Phase 5    /    配对分析','排除松弛失败后，混合方案仍有小幅提升',
     '点为平均 lDDT 差，横线为按靶标重采样 5,000 次的 95% 区间。正值表示优于直接 OpenMM。',
     'reports/h20_audit/rescore/paired.tsv     ·     reports/h20_audit/openmm_status.tsv',
     '对纯神经方法仅要求对照松弛成功。混合方法要求两边松弛均成功，因而分母不同。区间不含训练种子变异。双侧 Wilcoxon 检验去除零差，差值保留 12 位小数。')
def px(v):return 4.08+(v+.006)*345
for tick in [-.005,0,.005,.01]:
    box(px(tick),2.66,.018,2.85,'719199' if tick==0 else 'D6E2E7')
    words(px(tick)-.5,2.22,1,.36,'0' if not tick else f'{tick:+.3f}',13,muted,False,'center')
words(.67,2.2,3,.4,'方法与样本范围',14,muted,True)
words(10.05,2.2,1.42,.4,'平均差',14,muted,True,'center')
words(11.49,2.2,1.07,.4,'双侧 p',14,muted,True,'center')
for pos,r in enumerate(paired):
    y=3+pos*.69
    color=blue if r['model']==pure else teal
    label=('纯神经' if r['model']==pure else '混合方案')+(' · 全部' if r['scope']=='all' else ' · 成功')+'   n = '+r['n']
    words(.67,y-.23,3.32,.46,label,16,color,True)
    lo,hi,m=[float(r[k]) for k in ('ci_low','ci_high','improvement')]
    box(px(lo),y-.021,px(hi)-px(lo),.042,color)
    box(px(m)-.093,y-.093,.186,.186,color,True)
    words(10.05,y-.25,1.52,.5,f'{m:+.5f}',16,color,True,'center')
    words(11.49,y-.25,1.14,.5,pval(r["p"]),15,ink,False,'center')
take('成功子集的混合方案平均提高 0.00418。筛选成功样本可能改变靶标难度。')

page('Phase 5    /    指标','两种方案都降低了 RMSD，混合方案还提高了 lDDT',
     '相对直接 OpenMM，正值为改善。RMSD 取对照减模型，全原子仅用有实验监督的重原子。',
     'reports/h20_audit/rescore/primary.tsv     ·     67 个靶标，10 项比较采用 Holm 校正',
     '每项为配对均值差。双侧精确 Wilcoxon 符号秩检验按两种方案和五项指标做 Holm 校正。TM-score 使用 OST 内置 USalign 的独立结构比对。C3′ 和全原子均方根偏差分别进行刚体拟合，差异显著也要看实际量级。')
data=[['指标','纯神经改善','校正 p','混合改善','校正 p']]
for k,title in zip(['lddt','tm_score','gdt_ts','c3_rmsd','all_atom_rmsd'],['lDDT','TM-score','GDT-TS','C3′ RMSD（Å）','全原子 RMSD（Å）']):
    data.append([title]+[v for m in (pure,hybrid) for x in [primary[m,k]]
                         for v in (f"{float(x['improvement']):+.5f}",pval(x['holm10']))])
table(data,[3.6,2.25,1.9,2.3,1.95],height=3.43,size=16)
take('RMSD 平均改善均小于 0.03 Å。TM-score 和 GDT-TS 的差异均未达显著。')

page('Phase 5    /    运行状态','主对照两组共有 9 次 OpenMM 失败，脚本返回原输入',
     '直接松弛成功 63/67，一步后松弛成功 62/67。9 份回退 CIF 与各自松弛前文件逐字节一致。',
     'reports/h20_audit/openmm_status.tsv     ·     reports/h20_audit/openmm_cpu.tsv',
     'Mac 与服务器环境登记的 OpenMM 发行版均为 8.4.0，力场 XML 和松弛脚本哈希相同。CPU 强制用于加氢与能量最小化。原进程未保存完整环境，不能声称原平台复现。')
points([('6 次模板失败','9BCI、9BLM 和 9G4R 在两个流程中均失败','删除链内 AP7 或 CBV 后，相邻残基丢失一条外部连接。CPU 全部重现。'),
        ('3 次坐标 NaN','直接松弛为 9KGG，一步后松弛为 9EWW 和 9G7C','同版 CPU 各试三个种子，均未重现 NaN。原运行平台的原因仍待确认。'),
        ('报告方式','保留全部尝试，同时列出配对成功结果','运行成功只代表程序正常返回，还要检查位移、能量和收敛状态。')])
take('不能把这些回退样本用作力场陷入局部极小值的证据。')

page('Phase 5    /    残基配对','9C6J 的 C3′ RMSD 对残基配对方式敏感',
     '实验结构有两段缺失。OST 序列比对的 373 对中有 62 对编号不同，例如预测 313 对到实验 396。',
     'reports/h20_audit/metric_sensitivity.tsv     ·     reports/h20_audit/rescore/test_scores.tsv',
     '两种设置均由 OST 计算。新版启用 resnum_alignments，核对 .pt 的完整序列位置。9C6J 两种模式都用同一对单链。TM-score 由 USalign 独立计算，两种设置相同。')
r={(x['method'],x['alignment']):x for x in rows(audit/'metric_sensitivity.tsv') if x['pdb']=='9C6J'}
table([['方法','配对规则','配对数','C3′ RMSD（Å）','lDDT']]+
      [[label,title,x['rigid_pairs'],f"{float(x['c3_rmsd']):.3f}",f"{float(x['lddt']):.4f}"]
       for m,label in [('input','原始输入'),(pure,'纯神经两步')]
       for k,title in [('default','序列比对'),('label','已核实编号')] for x in [r[m,k]]],
      [2.6,2.6,1.8,3,2],height=3.2)
take('同一结构因配对不同相差约 27 Å。按编号重评后，精修使 C3′ RMSD 降低约 0.024 Å。')

page('Phase 5    /    立体化学','三项违例中位数均为零，仍有靶标存在问题',
     '每格表示至少出现一次该类违例的靶标数。每种方法均评估 67 条，同一靶标可有多种违例。',
     'reports/local_audit/violations_test67.tsv     ·     reports/h20_audit/cache_checks.tsv',
     '冲突、异常键长和异常键角按列独立计算中位数。三项中位数来自不同的排序，不能据此推断有多少靶标完全无违例。直接和混合松弛均含回退。')
viol=rows(local/'violations_test67.tsv')
table([['方法','原子冲突','异常键长','异常键角','任一违例']]+
      [[name]+[sum(int(x[m+'_'+k])>0 for x in viol) for k in ['n_clashes','n_bad_bonds','n_bad_angles','any']]
       for name,m in zip(names,methods)],[3.5,2.1,2.1,2.1,2.2])
take('纯神经两步仍有 34/67 条存在违例，混合方案为 23/67 条。')

page('Phase 5    /    序列筛查','补查序列包含关系后，主要判断保持一致',
     '表中为相对直接 OpenMM 的 lDDT 差。追加筛查去除与训练序列重叠的 9C6J、9QTJ 和 9G4I。',
     'reports/h20_audit/sequence_review.tsv     ·     reports/h20_audit/rescore/paired.tsv',
     '旧 clean65 仅剔除 9C6J 和 9QTJ。9G4I 完整包含在 4DS6 和 4FAU 中。依据历史序列元数据，将全局一致性或编辑相似度达到 80% 的序列，或短序列至少 12 nt、长度比至少 60% 的精确包含视为重叠。使用事后子集检验结论能否保持。')
data=[['分析范围','样本数','纯神经差值','双侧 p','混合差值','双侧 p']]
for scope,label in [('test67','冻结终测'),('screened64','追加筛查')]:
    a,b=[x for x in sens if x['metric']=='lddt' and x['subset']==scope and x['scope']=='all']
    data.append([label,a['n']]+[v for x in (a,b) for v in (f"{float(x['improvement']):+.5f}",f"{float(x['p']):.3g}")])
table(data,[2.6,1.5,2.2,1.6,2.2,1.9],height=2.36,size=16)
words(.67,4.96,12,.5,'再限双方松弛成功的 58 条，混合方案平均提高 0.00434，p = 0.000371。',18,ink,True)
take('64 条是事后分析子集，不能据此宣称通过了独立的家族外测试。')

page('FoldBench    /    比较对象','6 条额外样本均优于输入，对 OpenMM 的胜率不同',
     'FoldBench 15 条中有 9 条与 test67 同 ID。另 6 条此前已有数据记录，缺乏全新分布外样本的证据。',
     'reports/local_audit/fb_six.tsv     ·     reports/local_audit/containment.tsv',
     '8XZR 与 8XZO 序列相同，8V1I 完整包含在 8V1H 中。历史清单出现不等同于进入训练集。6 条上两种方法相对直接松弛的双侧 p 分别为 0.6875 和 0.3125。')
six=rows(local/'fb_six.tsv')
table([['靶标']+names]+[[r['pdb_id']]+[f'{float(r[m]):.3f}' for m in methods] for r in six],
      [1.6,2.2,2.7,2.5,3],height=3.43,size=16)
take('按默认 lDDT 计，纯神经两步胜直接松弛 2/6，混合方案胜 5/6。')

fb=rows(audit/'foldbench_replay.tsv')
a=[next(x for x in fb if x['pdb']=='8FB3' and x['model']==m) for m in methods]
page('FoldBench    /    多链结构','8FB3 的旧全原子 RMSD 只拟合了第一对链',
     '8FB3 旧值只用 718 个重原子，三链联合拟合使用 1,993 个。下表的 RMSD 单位为 Å。',
     'reports/h20_audit/foldbench_replay.tsv     ·     abrefine_rna/evaluation/evaluate_suite.py',
     '各列单位为 Å。联合拟合将所有映射链合并后做一次刚体变换。固定映射将输入的链和序列比对用于各方法，供敏感性分析。OST 默认 lDDT 不依赖这段自写 RMSD 函数。')
table([['方法','原链映射','旧值','联合拟合','固定输入映射']]+
      [[name,x['mapping'].replace('>','→').replace(',','  ')]+[f'{float(x[k]):.3f}' for k in ('old_aa','joint_aa','fixed_aa')] for name,x in zip(names,a)],
      [2.8,3.3,1.5,2,2.4],size=16)
take('固定输入映射后，纯神经两步只改善 0.022 Å。原先的 2.578 Å 不能归给模型。')

page('Phase 6 Prep    /    外部基线','QRNAS 设定为 500 步，38 条记录为成功',
     'QRNAS 是另一种 RNA 结构精修基线。67 条中有 10 条超时且仅有中间结果，19 条超时后回退。',
     'reports/h20_audit/qrnas_by_status.tsv     ·     reports/phase6_prep/qrnas_test_frozen_runtime.tsv',
     '状态 ok 依据运行日志。表中只使用成功组对应的原始输入。INF 和 RMSD 来自 Phase 6 评测器，不与 Phase 5 的 OST 结果横向混用。较容易完成的样本可能有选择偏差。')
qr=rows(audit/'qrnas_by_status.tsv')
table([['38 条成功样本的均值','对应输入','QRNAS 输出','评价方向']]+
      [[label,f"{float(x['input']):.5f}",f"{float(x['output']):.5f}",'越高越好' if i==0 else '越低越好']
       for i,(label,x) in enumerate(zip(['相互作用保真度 INF','C3′ RMSD（Å）','全原子 RMSD（Å）','每百原子冲突数'],[r for r in qr if r['status']=='ok']))],
      [4.4,2.5,2.5,2.6])
take('成功组的冲突减少，INF 和 RMSD 均未改善。成功组平均耗时约 149 秒。')

page('Phase 5    /    分层结果','6 条高质量输入中，3 条精修后 C3′ RMSD 增大',
     '按编号评估，输入 C3′ RMSD 低于 2 Å 的靶标从 4 条增至 6 条。末列为两步减输入，负值更好。',
     'reports/h20_audit/rescore/test_scores.tsv     ·     纯神经两步与原始输入逐条比较',
     '9C6J 和 9BZC 新进入该分层。样本很少，不能据此宣称普遍保护高质量输入。环区历史汇总只覆盖 36 条，缺乏逐例配对资料。')
g={k:float(r['c3_rmsd']) for k,r in scores.items()}
table([['靶标','输入 C3′（Å）','两步后（Å）','变化（Å）']]+
      [[i,f'{x:.4f}',f'{g[i,pure]:.4f}',f'{g[i,pure]-x:+.4f}'] for (i,m),x in g.items() if m=='input' and x<2],
      [2.3,3.2,3.2,3.3],height=3.42,size=16)
take('9OD4 的 C3′ RMSD 降低 0.264 Å，lDDT 却从 0.831 降至 0.779。')

page('复算验证    /    OST 与监督掩码','1,352 份结构的配对检查覆盖了哪些原子？',
     '验证集 414 份，测试集 938 份。对每个靶标，各方法的全原子 RMSD 采用相同的实验监督掩码。',
     'reports/h20_audit/rescore/README.md     ·     stereo_pairs.tsv     ·     reports/h20_audit/ost_replay.tsv',
     '67 个测试靶标中有 10 个各有一个受监督 C3′ 未进入 OST 骨架评分，全原子仍按完整监督掩码。旧 AB 和旧 V3 分别有 21 条和 15 条经立体检查后无配对，OST 返回零分。独立 FoldBench15 的 120 项历史 C3′ 和 lDDT 均可复现。')
points([('lDDT','立体检查后共核对 159,183 对残基，未发现位置错配','旧模型有 36 份结构经过滤后没有可比残基。表中保留 OST 实际返回的零分。'),
        ('骨架与全原子','C3′ 和全原子各自拟合，监督掩码决定全原子范围','67 个靶标每组共 190,365 个受监督重原子。输入全原子 RMSD 与 .pt 记录吻合。'),
        ('TM-score','OST 通过 USalign 独立比对结构','原测试表 804 个 TM-score 均复现到三位小数。该项没有强制按残基编号对齐。')])
take('配对依据来自本项目的完整序列和已知位置，不能把编号规则直接推广到其他数据集。')

page('证据范围    /    后续验证','哪些结论还需要新实验？',
     '审计核对了本地记录、H20 可读缓存与结构坐标。模型权重到完整预测的链条仍需重新运行。',
     'reports/h20_audit/RESULTS.md     ·     reports/local_audit/README.md     ·     docs/H20_TASK.md',
     '未读到旧目录的 402 个 OST 文件。现有结果可由可读记录解释，但不能证明每次训练的来源。重跑需要已授权的独立输出目录和算力。')
points([('端到端速度','纯神经两步计时 0.443 秒，直接松弛成功项平均 4.784 秒','两边包含的准备步骤不同，需统一起止点、硬件和失败处理后再报告倍数。'),
        ('新模型能力','N5、N6、N8 的结果仅来自 8 条样本的过拟合','QA 的 AUROC 为 0.977，但标签取决于样本来源，且两组评分定义不同。'),
        ('复现优先级','用锁定权重重推代表样本，再复查全部 67 条','保留原始输入和失败日志，独立验证 NaN、计时、重复种子与家族外泛化。')])
take('截至本次复核，第 8 轮只有验证结果。测试集结论仅适用于已有结构。')

path=root/'PPT/ABRefine_RNA_实验复核与组会汇报_20261218.pptx'
deck.save(path)
print(path,len(Presentation(path).slides))
