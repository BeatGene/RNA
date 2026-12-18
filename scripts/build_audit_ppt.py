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
paired=rows(audit/'paired.tsv')
sens=rows(audit/'sensitivity.tsv')

page('实验复核','RNA 结构精修能否超越直接做 OpenMM 松弛？',
     '冻结测试集共 67 个靶标。主要比较使用开启立体检查的默认 lDDT，分数越高越好。',
     'reports/h20_audit/paired.tsv     ·     reports/phase5/eval_test_frozen_67/per_target.tsv',
     '输入为 Protenix 排名第一的预测。直接松弛作为对照。纯神经连续修正两次，混合方法在一次修正后调用相同力场。以下数字为按靶标配对的均值。')
table([['方法','平均 lDDT','相对直接松弛','双侧 p','胜 / 平 / 负'],
       ['原始输入','0.6656','—','—','—'],['直接 OpenMM','0.6843','对照','—','—'],
       ['纯神经两步','0.6863','+0.00194','0.957','34 / 3 / 30'],
       ['一步 + OpenMM','0.6899','+0.00560','0.00105','39 / 11 / 17']],[3.3,2.2,2.5,1.8,2.4])
take('混合方案的默认 lDDT 有小幅提升。纯神经两步与直接松弛的差异未达显著。')

page('Phase 0–4    /    选模','验证集选出第 6 轮权重，终测检验其表现',
     '全原子 R1 模型以三维几何为输入。两步推理的位移系数依次为 1.0 和 0.5。',
     'reports/h20_audit/history.tsv     ·     reports/h20_audit/epoch6.tsv     ·     reports/local_audit/README.md',
     '109 条包含重复保存的轮次。18 份文件相同，3 份为更早的截取。早期吞吐对比同时改变分子表示、邻居数和批大小。Phase 2 图中的梯度倍数为绘图常量。Phase 3 几何模型加松弛相对输入的 TM 和 GDT 检验 p 分别为 0.108 和 0.077。')
points([('基线诊断','旧模型的 lDDT 对立体检查很敏感','关闭检查后，大部分掉分消失。过拟合实验仅使用 8 条样本。'),
        ('训练记录','10 轮累计处理 64,706 个样本','训练索引中有 151,220 个构象。21 份本地日志的 109 条记录均与 H20 相符。'),
        ('验证集选模','第 6 轮单步 lDDT 为 0.6239，两步为 0.6308','两步相对直接松弛在验证集上的 p 约为 0.021，冻结终测为 0.957。')])
take('选模使用 69 条验证样本。终测结论以 67 条冻结样本为准。')

page('Phase 5    /    配对分析','排除松弛失败后，混合方案仍有小幅提升',
     '点为平均 lDDT 差，横线为按靶标重采样 5,000 次的 95% 区间。正值表示优于直接 OpenMM。',
     'reports/h20_audit/paired.tsv     ·     reports/h20_audit/openmm_status.tsv',
     '对纯神经方法仅要求对照松弛成功。混合方法要求两边松弛均成功，因而分母不同。区间不含训练种子变异。双侧 Wilcoxon 检验去除零差，差值保留 12 位小数。')
def px(v):return 4.08+(v+.006)*345
for tick in [-.005,0,.005,.01]:
    box(px(tick),2.66,.018,2.85,'719199' if tick==0 else 'D6E2E7')
    words(px(tick)-.5,2.22,1,.36,'0' if not tick else f'{tick:+.3f}',13,muted,False,'center')
words(.67,2.2,3,.4,'方法与样本范围',14,muted,True)
words(10.05,2.2,1.42,.4,'平均差',14,muted,True,'center')
words(11.49,2.2,1.07,.4,'双侧 p',14,muted,True,'center')
for pos,r in enumerate(r for r in paired if r['split']=='test67' and r['metric']=='lddt'):
    y=3+pos*.69
    color=blue if r['model']==pure else teal
    label=('纯神经' if r['model']==pure else '混合方案')+(' · 全部' if r['subset']=='all' else ' · 成功')+'   n = '+r['n']
    words(.67,y-.23,3.32,.46,label,16,color,True)
    lo,hi,m=[float(r[k]) for k in ('ci_low','ci_high','improvement')]
    box(px(lo),y-.021,px(hi)-px(lo),.042,color)
    box(px(m)-.093,y-.093,.186,.186,color,True)
    words(10.05,y-.25,1.52,.5,f'{m:+.5f}',16,color,True,'center')
    words(11.49,y-.25,1.14,.5,f"{float(r['p']):.3g}",15,ink,False,'center')
take('成功子集的混合方案平均提高 0.00362。筛选成功样本可能改变靶标难度。')

page('Phase 5    /    指标','纯神经两步的优势随指标而变',
     '正值均表示改善。RMSD 用对照减模型。全原子一行展示历史配对口径，修订结果见第 13 页。',
     'reports/h20_audit/sensitivity.tsv     ·     test67 / all',
     '双侧 Wilcoxon 检验未校正多重比较。最后两项使用历史评测口径。固定配对复核保留了类似量级的差异。')
data=[['指标','纯神经改善','双侧 p','混合改善','双侧 p']]
for k,title in zip(['lddt','lddt_no_stereo','tm_score','gdt_ts','c3_rmsd','all_atom_rmsd'],['默认 lDDT','关闭立体检查的 lDDT','TM-score','GDT-TS','C3′ RMSD（Å）','全原子 RMSD（Å）']):
    r=[x for x in sens if x['subset']=='test67' and x['scope']=='all' and x['metric']==k]
    data.append([title]+[v for x in r for v in (f"{float(x['improvement']):+.5f}",f"{float(x['p']):.3g}")])
table(data,[3.9,2.2,1.9,2.1,1.9],height=3.43,size=16)
take('RMSD 的差异达到统计显著，但均值只改善约 0.01 至 0.03 Å。各项 p 值未经多重校正。')

page('Phase 5    /    运行状态','9 次 OpenMM 失败后，脚本原样返回输入',
     '直接松弛成功 63/67，一步后松弛成功 62/67。9 份回退 CIF 与各自松弛前文件逐字节一致。',
     'reports/h20_audit/openmm_status.tsv     ·     reports/h20_audit/openmm_cpu.tsv',
     'Mac 与服务器环境登记的 OpenMM 发行版均为 8.4.0，力场 XML 和松弛脚本哈希相同。CPU 强制用于加氢与能量最小化。原进程未保存完整环境，不能声称原平台复现。')
points([('6 次模板失败','9BCI、9BLM 和 9G4R 在两个流程中均失败','删除链内 AP7 或 CBV 后，相邻残基丢失一条外部连接。CPU 全部重现。'),
        ('3 次坐标 NaN','直接松弛为 9KGG，一步后松弛为 9EWW 和 9G7C','同版 CPU 各试三个种子，均未重现 NaN。原运行平台的原因仍待确认。'),
        ('报告方式','保留全部尝试，同时列出配对成功结果','运行成功只代表程序正常返回，还要检查位移、能量和收敛状态。')])
take('不能把这些回退样本用作力场陷入局部极小值的证据。')

page('Phase 5    /    残基配对','9C6J 的 C3′ RMSD 对残基配对方式敏感',
     '实验结构有两段缺失。OST 序列比对的 373 对中有 62 对编号不同，例如预测 313 对到实验 396。',
     'reports/h20_audit/9C6J_ost_pairs.tsv     ·     reports/h20_audit/fixed.tsv',
     '原始 OST 使用序列比对。固定配对使用该项目已知的 label_seq_id 和公共原子集合，并独立进行刚体拟合。编号匹配需要映射依据，不能直接套用到其他数据。')
r=[r for r in rows(audit/'fixed.tsv') if r['pdb']=='9C6J' and r['model'] in ('input',pure)]
table([['方法','OST 配对数','OST C3′','固定配对数','固定 C3′']]+
      [[label,'373',f"{float(x['original_c3']):.3f} Å",x['common_c3'],f"{float(x['fixed_c3']):.3f} Å"] for label,x in zip(['原始输入','纯神经两步'],r)],
      [2.8,2.2,2.4,2.4,2.2],height=2.37)
words(.67,4.97,11.9,.5,'同一口径内，纯神经两步分别改善 0.009 Å 和约 0.024 Å。',19,ink,True)
take('两列 RMSD 相差约 27 Å，主要来自配对变化。精修效果要在同一列内比较。')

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
     '旧 clean65 去掉 9C6J 和 9QTJ。9G4I 的 296 个核苷酸还完整包含在训练条目 4DS6 和 4FAU 中。',
     'reports/h20_audit/sequence_review.tsv     ·     reports/h20_audit/sensitivity.tsv',
     '依据历史序列元数据，将全局一致性和编辑相似度达到 80% 的序列，或短序列至少 12 nt、长度比至少 60% 的精确包含视为重叠。使用事后子集检验结论能否保持。')
data=[['分析范围','样本数','纯神经差值','双侧 p','混合差值','双侧 p']]
for scope,label in [('test67','冻结终测'),('screened','追加筛查')]:
    a,b=[x for x in sens if x['metric']=='lddt' and x['subset']==scope and x['scope']=='all']
    data.append([label,a['n']]+[v for x in (a,b) for v in (f"{float(x['improvement']):+.5f}",f"{float(x['p']):.3g}")])
table(data,[2.6,1.5,2.2,1.6,2.2,1.9],height=2.36,size=16)
words(.67,4.96,12,.5,'再限双方松弛成功的 58 条，混合方案平均提高 0.00386，p = 0.000531。',18,ink,True)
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

page('Phase 5    /    分层结果','高质量输入只有 4 条，均值由一条改善主导',
     '按原始 OST 输入 C3′ RMSD 低于 2 Å 筛选。纯神经两步使其中 3 条的 C3′ RMSD 略有增加。',
     'reports/h20_audit/fixed.tsv     ·     reports/local_audit/violations_test67.tsv     ·     reports/phase5/stem_loop_summary.json',
     '固定配对后，9C6J 和 9BZC 也进入这一分层。9OD4 的默认 lDDT 同时从 0.831 降到 0.782。分层结果受残基对应关系影响，不能证明模型能保护所有高质量输入。')
sub=rows(audit/'fixed.tsv')
g={(r['pdb'],r['model']):float(r['original_c3']) for r in sub}
table([['靶标','输入 C3′（Å）','两步后（Å）','变化（Å）']]+
      [[i,f'{x:.3f}',f'{g[i,pure]:.3f}',f'{g[i,pure]-x:+.3f}'] for (i,m),x in g.items() if m=='input' and x<2],
      [2.3,3.2,3.2,3.3],height=2.88)
words(.67,5.31,12,.44,'环区分析只覆盖 36 条。纯神经与直接松弛的平均改善相差 0.0266 Å，缺少配对检验。',16,muted)
take('9OD4 的 C3′ RMSD 降低 0.263 Å，默认 lDDT 却从 0.831 降至 0.782。')

ost=rows(audit/'ost_replay.tsv')
assert len(ost)==120 and all(r['match_c3']==r['match_lddt']=='1' for r in ost)
page('复算验证    /    OST 与自写评测','FoldBench 的 120 条 C3′ 和默认 lDDT 均可重现',
     '在 H20 原 OST 环境重新读取结构，逐条核对 15 个靶标的 8 种输入或输出，结果均吻合至三位小数。',
     'reports/h20_audit/ost_replay.tsv     ·     reports/h20_audit/rmsd_replay.tsv     ·     reports/h20_audit/paired.tsv',
     '普通评分的链映射与刚体拟合映射有 35 条不同。旧全原子评测只选第一对链。test67 另有 7 个靶标存在首位 GTP 过滤问题。9UW0 的四份输出在新严格口径下保留空值。')
points([('OST 多链比对','35 条记录的普通映射与刚体拟合映射不同','C3′ RMSD 使用刚体映射。不能直接用普通评分的链映射替代。'),
        ('项目全原子评测','修正首位 GTP 处理，无法核准的残基配对留空','test67 中有 7 个靶标受影响。9UW0 含修饰残基，4 份严格配对结果待核。'),
        ('固定编号复核','test67 两步模型的全原子 RMSD 比直接松弛低 0.02945 Å','混合方案低 0.01885 Å。各方法使用相同的已知残基编号和公共重原子。')])
take('历史分数可以重现。不同方法的结构变化要在同一套残基与链对应关系下比较。')

page('证据范围    /    后续验证','哪些结论还需要新实验？',
     '审计核对了本地记录、H20 可读缓存与结构坐标。模型权重到完整预测的链条仍需重新运行。',
     'reports/h20_audit/RESULTS.md     ·     reports/local_audit/README.md     ·     docs/H20_TASK.md',
     '未读到旧目录的 402 个 OST 文件。现有结果可由可读记录解释，但不能证明每次训练的来源。重跑需要已授权的独立输出目录和算力。')
points([('端到端速度','纯神经两步计时 0.443 秒，直接松弛成功项平均 4.784 秒','两边包含的准备步骤不同，需统一起止点、硬件和失败处理后再报告倍数。'),
        ('新模型能力','N5、N6、N8 的结果仅来自 8 条样本的过拟合','QA 的 AUROC 为 0.977，但标签取决于样本来源，且两组评分定义不同。'),
        ('复现优先级','用锁定权重重推代表样本，再复查全部 67 条','保留原始输入和失败日志，独立验证 NaN、计时、重复种子与家族外泛化。')])
take('当前最有证据支持的是混合方案对默认 lDDT 的小幅提升。')

path=root/'PPT/ABRefine_RNA_实验复核与组会汇报_20261218.pptx'
deck.save(path)
print(path,len(Presentation(path).slides))
