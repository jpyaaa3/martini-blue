import fs from 'node:fs/promises';
import path from 'node:path';
import {pathToFileURL,fileURLToPath} from 'node:url';
const {Presentation,PresentationFile}=await import((process.env.ARTIFACT_TOOL_ENTRY ? pathToFileURL(process.env.ARTIFACT_TOOL_ENTRY) : "@oai/artifact-tool"));
const {makeSpeakerNotesParagraphs}=await import(pathToFileURL(process.env.ARTIFACT_TOOL_UTILS));
const dir=path.dirname(fileURLToPath(import.meta.url));
const p=Presentation.create({slideSize:{width:1280,height:720}});
const ink='#2A1F15', teal='#805331', bg='#F4EAD0', pale='#FAF3DC', white='#FFF9EB';
const lin={style:'solid',fill:'none',width:0};
function txt(s,t,x,y,w,h,pt=24,c=ink,b=false){
 const center = s===p.slides.items[0] || (p.slides.items.length===15 && s===p.slides.items[14]);
 let sh=s.shapes.add({name:t.slice(0,40),geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:lin});
 sh.text=t;sh.text.style={typeface:pt>=32?'Quicksand':'Inter',fontSize:pt+'pt',color:c,bold:b,alignment:center?'center':'left',verticalAlignment:'middle',insets:{left:0,right:0,top:0,bottom:0}};return sh;
}
function page(title){let s=p.slides.add();s.background.fill=bg;if(title)txt(s,title,60,32,1160,91,33,ink,true);return s}
async function img(s,n,x,y,w,h){let ratio=n==='gan-demo'?1437/471:n==='idt-architecture'?2314/528:(n.startsWith('z')||n.includes('talk-crops'))?1.5:624/336;let aw=Math.min(w,h*ratio),ah=aw/ratio;s.shapes.add({name:'Image frame',geometry:'roundRect',position:{left:x+(w-aw)/2-4,top:y+(h-ah)/2-4,width:aw+8,height:ah+8},fill:'#FAF3DC',line:{style:'solid',fill:'#B5A582',width:1}});let blob=await fs.readFile(path.join(dir,n+'.png'));s.images.add({blob,contentType:'image/png',position:{left:x,top:y,width:w,height:h},fit:'contain'});}
function notes(s,time,body,src){s.speakerNotes.text=makeSpeakerNotesParagraphs({cues:[time,...body],sources:src.map(v=>v.startsWith('http')?v:'martini-blue / logs/runs/'+v)});}
function table(s,data,x,y,widths,rowH,pt){let t=s.tables.add({rows:data.length,columns:widths.length,left:x,top:y,width:widths.reduce((a,b)=>a+b),height:rowH*data.length,columnWidths:widths,values:data});for(let r=0;r<data.length;r++){t.rows[r].height=rowH;for(let c=0;c<widths.length;c++){let cell=t.getCell(r,c);cell.fill=r===0?'#5C3A20':(r%2?pale:'#ECE0BC');cell.text.style={typeface:'Inter',fontSize:pt+'pt',bold:r===0||c===0,color:r===0?white:ink,alignment:c===0?'left':'center',verticalAlignment:'middle'};}}t.borders.assign({fill:'#D4C5A0',width:1,style:'solid'});}
let s=page();
txt(s,'Another GPU, or another camera?',60,27,1160,112,43,ink,true);
txt(s,'Can a second view recover what a raindrop hides?',60,144,1160,68,24,teal);
for(let i=0;i<2;i++){await img(s,['left','right'][i],60+i*585,233,565,305);txt(s,['Wet left camera','Wet right camera'][i],60+i*585,550,565,56,20,teal,true);}
txt(s,'Dongha Kim, Injae Kim and Junpyo Lee',60,629,1160,48,18);
notes(s,'Opening · 0:45',['Have you priced a graphics card lately? Before asking for a better one, we wondered what a second camera could do. Look at these pictures of the same corridor. The mural appears in both, but the bright drops land in different places. If the left camera loses a brushstroke, perhaps the right camera can lend it back.','We tested 106 wet stereo pairs from 16 scenes, comparing that idea with two models that restore one image at a time. We did not measure purchase price or energy. We measured what a robot would actually get back: image quality, recognizable objects and lines, and time per frame.'],['zed2-libsgm-v1/comparison.jpg']);
async function paper(s,n,x,y,w,h){let blob=await fs.readFile(path.join(dir,n+'.png'));s.images.add({blob,contentType:'image/png',position:{left:x,top:y,width:w,height:h},fit:'contain'});}
function patchGrid(s,x,y,values){const size=38;for(let r=0;r<5;r++)for(let c=0;c<5;c++){let v=values[r][c];let color=v.toString(16).padStart(2,'0');s.shapes.add({name:'Schematic pixel',geometry:'rect',position:{left:x+c*size,top:y+r*size,width:size-1,height:size-1},fill:'#'+color.repeat(3),line:lin});}}
async function introduce(m){
if(m==='yam'){
s=page('Yamashita: choose one eye for each region');
await paper(s,'yam-fig2',57,136,610,515);
txt(s,'Align the two views.',718,180,491,91,29,ink,true);
txt(s,'Group pixels that disagree.',718,295,490,109,25);
txt(s,'Compare brightness and texture. Copy one eye for the whole region.',718,431,490,160,24,teal,true);
notes(s,'Method · 0:35',['This is Figure 2 from Yamashita and colleagues. The same house appears in the two inputs, with noise at different positions. The lower panels illustrate the noise regions and the registration step. In our implementation GPU stereo matching handles alignment. We then compare brightness and texture in each candidate region to pick one view for that entire region. On the next slide, notice what happens when a whole region is copied correctly or incorrectly.'],['https://www.robot.t.u-tokyo.ac.jp/~yamashita/paper/A/A024Final.pdf','zed2-cuda-yam-v1/report.md']);}
if(m==='fusion'){
s=page('Context fusion: choose a blend at each pixel');
const base=Array.from({length:5},()=>[180,80,80,80,180]);
const grid=c=>base.map((row,r)=>row.map((v,i)=>r===2&&i===2?c:v));
for(const [i,name,val] of [[0,'Left',200],[1,'Aligned right',80],[2,'Blended output',110]]){let x=[90,396,942][i];txt(s,name,x-5,152,300,51,22,teal,true);patchGrid(s,x,226,grid(val));txt(s,'Center = '+val,x,430,255,58,21,ink,true);}
txt(s,'→',630,274,65,72,36,teal,true);
txt(s,'α = 0.75',700,279,210,70,26,ink,true);
txt(s,'Nearby pixels support the darker stripe.',64,540,1150,56,25,ink,true);
txt(s,'Illustrative blend: 0.25 × 200 + 0.75 × 80 = 110.',64,601,1160,54,21);
notes(s,'Method · 0:35',['This drawing illustrates our own context-fusion code. Read the two aligned grids first: both show a dark stripe. The center pixel is unexpectedly bright on the left. Nearby positions where both views agree lend more support to the darker right candidate. Suppose the algorithm assigns a right weight of 0.75. The two center values blend to 110. The weight shown is illustrative, not a measurement. The real method estimates a separate weight per pixel from local color support.'],['https://github.com/jpyaaa3/martini-blue/blob/Lee/tools/stereo_fusion.py','zed2-weight-val89-v1/records.json']);}
if(m==='gan'){
s=page('DeRaindrop: learn where to restore');
await paper(s,'gan-fig2',66,145,1148,329);
txt(s,'Recurrent attention guides the generator toward droplet regions.',62,492,1155,88,25,ink,true);
txt(s,'The discriminator is used during training.',62,590,1150,62,21,teal);
notes(s,'Method · 0:35',['This is Figure 2 from Qian and colleagues. Follow the upper path from left to right. The recurrent network progressively estimates an attention map. The generator uses that map and the wet image to recover the background. The discriminator on the lower branch supplies a training signal. At test time we give the generator a single wet image. The next slide shows what the trained model did on our ZED 2 crops.'],['https://openaccess.thecvf.com/content_cvpr_2018/papers/Qian_Attentive_Generative_Adversarial_CVPR_2018_paper.pdf']);}
if(m==='idt'){
s=page('IDT: restore one image at several scales');
await paper(s,'idt-architecture',63,180,1150,270);
txt(s,'Window attention captures local patterns.',60,485,1160,72,25,ink,true);
txt(s,'Spatial attention connects more distant parts of the scene.',60,572,1160,72,23);
notes(s,'Method · 0:35',['This is the architecture figure from the authors’ IDT repository. An encoder processes the wet input at several resolutions; the decoder reconstructs the output with skip connections to the matching stages. Window attention captures local information and spatial attention provides longer-range context. We evaluated the raindrop weights using only the wet left image. Next are two examples from that evaluation.'],['https://github.com/jiexiaou/IDT/blob/main/fig/architecture.png']);}}
const examples=JSON.parse(await fs.readFile(path.join(dir,'zed2-talk-crops/examples.json'),'utf8'));
const cases=[
['yam','Yamashita copies one view per region','Some bright drops shrink; others reappear on a clear wall.','Look at the bright spots over the building and the red edge in the top row. Several shrink when a region is copied from the other view, although other spots remain. In the bottom row the wet wall is already close to the reference. The output adds conspicuous bright fragments. Choosing a whole region can carry an unwanted feature over with it. The very large drop in local PSNR is possible because the input patch started extremely close to the reference.'],
['fusion','Context fusion blends more cautiously','The car improves locally, but droplets survive on the pavement.','In the top row, look around the rear of the car. Fusion changes parts of the bright rings, yet some remain quite visible against the dark paint. The bottom row is a much smaller loss. The pavement and painted line look similar at first glance; the droplets remain, and the measured luminance error rises slightly. This cautious behavior limits both the damage and the amount recovered in these examples.'],
['gan','DeRaindrop uses attention to guide a generator','The window frame becomes clearer; the sky darkens.','Compare the horizontal window bar and the bright area around it. The generator suppresses some of the mottled droplet texture and the frame becomes easier to follow. Now look at the sky. The clean target is smooth blue; the restored sky becomes darker and still contains bright spots. A learned change can move brightness farther from the reference even when it removes some texture.'],
['idt','IDT reconstructs one image with a transformer','IDT clears much of the window, but also darkens the sky.','The top crop is exactly the same location as the successful DeRaindrop example. IDT suppresses more of the mottling here, and the broad dark region resembles the reference more closely. In the bottom crop the clean sky is blue, while the output is very dark and retains pronounced droplet texture. The best method on average can still make a particular patch significantly worse. The sky examples come from the same capture, at different horizontal positions.']
];
for(const [m,title,caption,script] of cases){
 await introduce(m);
 s=page(title);
 if(m==='yam'||m==='fusion'){
 const xs=[180,447,714,981];
 const names=['Wet left','Raw wet right','Restored left','Clean left'];
 for(let j=0;j<4;j++)txt(s,names[j],xs[j],127,255,44,18,teal,true);
 for(const [i,kind] of ['gain','loss'].entries()){
 const yy=184+198*i,e=examples[m+'_'+kind];
 txt(s,i?'Loss':'Gain',36,yy+36,139,48,23,ink,true);
 txt(s,(e.db>0?'+':'')+e.db.toFixed(2)+' dB',36,yy+83,142,44,17,teal);
 for(const [j,key] of ['wet','raw','out','ref'].entries()) await img(s,'zed2-talk-crops/'+m+'_'+kind+'_'+key,xs[j],yy,246,164);}
 txt(s,m==='fusion'?'Fusion reduces bright rings on the car. Drops remain on the pavement.':'Bright spots from the right view appear on the clean-looking wall.',36,603,1210,66,23,ink,true);
 if(m==='fusion') notes(s,'Examples · 0:45',[script,'The second column is cropped directly from the wet right camera frame at the same image coordinates as the wet left. Scene features can shift between the two views. Each score is the change in Y-PSNR over the same crop relative to the wet left.'],['zed2-libsgm-v1','zed2-talk-crops/examples.json']); else notes(s,'Examples · 0:45',['Compare the raw right camera view with the restored left wall. Both input crops use identical image coordinates, so the same object can appear at different positions. Scores are local changes in Y-PSNR from the wet left.'],['zed2-cuda-yam-v1/report.md','zed2-talk-crops/examples.json']);
 if(m==='yam'){
 s=page('Yamashita with clean-reference hints');
 for(let j=0;j<4;j++)txt(s,['Wet left','Raw wet right','Open-book result','Clean left'][j],xs[j],127,255,44,18,teal,true);
 for(const [i,kind] of ['gain','loss'].entries()){
 const yy=184+198*i;
 txt(s,i?'Wall':'Building',36,yy+36,140,48,22,ink,true);
 txt(s,i?'0.00 dB':'+6.91 dB',36,yy+83,142,44,17,teal);
 for(const [j,key] of ['wet','raw','oracle','ref'].entries())await img(s,'zed2-talk-crops/yam_'+kind+'_'+key,xs[j],yy,246,164);}
 txt(s,'Clean-reference hints help clear the building and preserve the wall.',36,603,1210,66,23,ink,true);
 notes(s,'Examples · 0:30',['These are the same two crops as on the previous slide. The open-book method estimates disparity from the clean pair and uses the clean left reference to choose one wet view per candidate region by luminance error. The output takes its pixels from the wet views. Scores show local Y-PSNR change from wet left. The building improves by 6.91 dB versus 1.46 dB with automatic decisions. The wall crop is pixel-identical to the wet left, versus a loss of 26.60 dB with automatic decisions.'],['zed2-method-oracles-v1','zed2-talk-crops/examples.json']);
 }
 if(m==='yam'){
 s=page('Li GFF on the same building and wall');
 const xx=[40,284,528,772,1016];
 const headers=['Wet left','Raw wet right','Closed book','Open book','Clean left'];
 for(let j=0;j<5;j++)txt(s,headers[j],xx[j],115,232,42,18,teal,true);
 for(const [i,tag] of ['gain','loss'].entries()){
 const top=170+207*i;
 const files=['yam_'+tag+'_wet','yam_'+tag+'_raw','li_'+tag+'_wet','li_'+tag+'_hint','yam_'+tag+'_ref'];
 for(const [j,file] of files.entries())await img(s,'zed2-talk-crops/'+file,xx[j],top,222,148);
 txt(s,i?'Wall':'Building',xx[0],top+151,225,40,17,teal,true);
 txt(s,i?'−24.80 dB':'+2.55 dB',xx[2],top+151,225,40,17,teal,true);
 txt(s,i?'−2.03 dB':'+6.62 dB',xx[3],top+151,225,40,17,teal,true);}
 txt(s,'Hints reduce damage on the wall. They do not fully preserve it.',40,607,1200,62,23,ink,true);
 notes(s,'Examples · 0:30',['The raw right column shows the original camera crop at the same image coordinates. Restoration uses a disparity warp internally. Each dB value is the change in crop Y-PSNR from the wet left. Building: 010/004 at (72,48). Wall: 007/001 at (72,192). Both crops are 144 by 96. The open-book diagnostic uses clean disparity and selects the initial eye by luminance error to the clean left. Guided filtering and the two-scale blend still operate. The wall begins unusually close to the clean reference.'],['zed2-gff106-v1/records.json','https://doi.org/10.1109/TIP.2013.2244222']);
 }
 continue;}
 for(let j=0;j<3;j++) txt(s,['Wet input','Restored','Clean reference'][j],243+j*318,118,302,44,19,teal,true);
 for(let i=0;i<2;i++){let kind=['gain','loss'][i],e=examples[m+'_'+kind];let yy=172+i*210;
 txt(s,i?'Loss':'Gain',60,yy+35,165,52,24,ink,true);
 txt(s,(e.db>0?'+':'')+e.db.toFixed(2)+' dB',60,yy+88,175,48,19,teal);
 for(let j=0;j<3;j++)await img(s,'zed2-talk-crops/'+m+'_'+kind+'_'+['wet','out','ref'][j],243+j*318,yy,285,190);}
 txt(s,caption,60,612,1160,64,23,ink,true);
 notes(s,'Examples · 0:45',[script,'Read each row left to right. The clean reference was used to identify and score examples after restoration. The method saw only the wet input or inputs. Patch scores illustrate a local effect and are not estimates of average performance.'],['zed2-cuda-yam-v1/report.md','zed2-four-v1/report.md',...['gain','loss'].map(k=>{let e=examples[m+'_'+k];return 'Example '+e.scene+'/'+e.case+', crop ('+e.x+', '+e.y+'), 144 x 96';})]);}
s=page('How much time does restoration buy?');
table(s,[['Method','Median','p95','PSNR','Boxes kept','Lines kept'],['Wet input','—','—','22.65 dB','63 / 118','72.22%'],['Yamashita','8.35 ms','9.66 ms','22.47 dB','60 / 118','70.83%'],['Fusion','9.35 ms','10.85 ms','22.91 dB','62 / 118','72.25%'],['DeRaindrop','44.10 ms','44.53 ms','24.82 dB','69 / 118','79.84%'],['IDT','343.91 ms','349.58 ms','25.37 dB','92 / 118','84.68%']],60,134,[217,170,170,185,212,206],61,18);
txt(s,'One RTX A6000, batch size 1, host-to-device and return transfers included.',60,552,1155,87,22,teal,true);
notes(s,'Runtime and quality · 1:05',['The two stereo methods are fast enough to leave room within a 33-millisecond frame budget. But compare fusion with doing nothing: line retention is 72.25 versus 72.22 percent, and one fewer reference box is retained. Both single-image models preserve more objects and lines. DeRaindrop takes 44 milliseconds, while IDT retains the most boxes and costs about a third of a second.','The timing comparison used the same physical A6000, ten warm-up runs per method, alternating execution order across captures, and decoded host input through host output. The box denominator counts detections from clean references across captures; it is not a human annotation set.'],['zed2-matched-latency-v1/timings.json','zed2-cuda-yam-v1/report.md']);
s=page('How much do clean-reference hints help stereo?');
table(s,[['Method','Wet inputs only','Full oracle','PSNR gain'],['Yamashita','22.47 dB','25.24 dB','+2.77 dB'],['Context fusion','22.91 dB','27.66 dB','+4.74 dB']],60,157,[290,280,290,300],82,22);
txt(s,'Yamashita chooses one eye for each candidate region.',62,434,1150,67,24,ink,true);
txt(s,'Fusion chooses a separate blend weight at each pixel.',62,509,1150,67,24,ink,true);
notes(s,'Oracle diagnosis · 1:15',['Did the second camera actually contain useful information? For this diagnostic we estimated disparity using a clean stereo pair, then supplied clean target brightness for the decision. Yamashita still has to choose one wet view for an entire candidate region. Fusion can tune the blend continuously for each pixel. Only wet pixels contribute color.','Measured across the same 106 pairs, the practical systems reach 22.47 and 22.91 decibels. Their own oracles reach 25.24 and 27.66. This is evidence that the second view contains recoverable signal and that our practical rules leave some of it unused. The oracle has access a robot would not have. It also optimizes brightness, so it need not maximize object detection or line retention.'],['zed2-method-oracles-v1/records.json','zed2-cuda-yam-v1/report.md']);
s=page('Learning to use the second camera');
await img(s,'left',60,158,558,301);await img(s,'right',657,158,558,301);
txt(s,'The camera supplies another observation.',60,479,1155,67,26,ink,true);
txt(s,'A model can learn where to look and when to trust it.',60,555,1155,80,26,teal,true);
notes(s,'Interpretation · 0:55',['We began by asking the camera and the model to compete. The open-book result suggests why they can also complement one another. A second view supplies evidence about the scene. A learned method can use both images to decide where the useful evidence is and how to combine it.','Shi and colleagues demonstrate a concrete example in Stereo Waterdrop Removal with Row-wise Dilated Attention. Their network exchanges information between stereo views along image rows. We used their dataset but did not evaluate that network here. Our experiment motivates this direction; the published model shows someone has implemented it.'],['https://arxiv.org/abs/2108.03457','https://github.com/VivianSZF/Stereo-Waterdrop-Removal','zed2-method-oracles-v1/summary.json']);
s=page();
txt(s,'Thank you',60,190,1160,153,65,ink,true);
txt(s,'Questions?',60,395,1160,91,32,teal,true);
notes(s,'Close · 0:15',['The second view has useful detail. The difficult part is knowing when to use it. Thank you for listening. We are happy to take questions.'],[]);
s=page('Q&A   What did each hint contribute?');
txt(s,'Mean PSNR across 106 pairs',62,145,1100,54,23,teal,true);
table(s,[['Disparity from','Automatic fusion','Oracle view choice'],['Wet stereo pair','22.91 dB','24.64 dB'],['Clean stereo pair','23.65 dB','27.46 dB']],60,230,[401,335,424],100,25);
txt(s,'IDT on the same test set: 25.37 dB',62,575,1150,67,25);
notes(s,"Backup · separate hard pixel-choice diagnostic",["This earlier diagnostic selects a whole pixel from either eye. It differs from the two method-specific oracles in the main talk. Read this table in two directions. The rows tell us which images supplied the disparity. The columns tell us how we decided what to put in the output. The top-left cell is the practical stereo system: estimate the shift from the wet pair, then let fusion choose the blend.","Move down one cell. We now estimate the shift from a clean pair of the same scene. This gives the method a better address in the right image. The color it actually copies still comes from the wet right image. That one change takes automatic fusion to 23.65 decibels.","Now move across. The oracle looks at the clean target brightness and picks whichever wet pixel comes closer. If there is no valid right candidate, it keeps the left pixel. With wet-pair disparity, this brings us to 24.64. When both decisions get reference help, we reach 27.46.","That exceeds IDT on average PSNR. It tells us the second camera really did capture useful signal. It does not make the oracle deployable: at run time a robot does not have the clean photograph, and brightness error is exactly what we asked the oracle to minimize."],['zed2-clean-disparity-fusion-v1/records.json','zed2-eye-oracle-v1/records.json']);
s=page('Q&A   Did stereo ever make the wet image worse?');
table(s,[['Method','SSIM','Boxes retained','Line retention'],['Wet input','0.8160','63 / 118','72.22%'],['Yamashita','0.8088','60 / 118','70.83%'],['Fusion','0.8183','62 / 118','72.25%']],60,165,[275,245,315,325],77,23);
txt(s,'Yamashita fell below baseline on all four quality metrics.\nFusion gained 0.03 percentage points in line retention.',60,520,1155,110,23);
notes(s,"Q&A · about 35 seconds",["Yes. Yamashita fell below the wet-input baseline on PSNR, SSIM, object retention and line retention. Fusion improved PSNR and SSIM slightly, while its line and object scores stayed near the baseline. A retained box means the detection matched one from the clean image. These are detector-consistency counts, not human-labeled ground truth, and the denominator adds the counts across repeated captures."],['zed2-cuda-yam-v1/report.md','zed2-four-v1/report.md']);
s=page('Q&A   Is the open-book comparison fair to IDT?');
table(s,[['Method','PSNR','SSIM','Boxes retained','Line retention'],['Yamashita oracle','25.24 dB','0.8398','52 / 118','75.64%'],['Fusion oracle','27.66 dB','0.8921','92 / 118','82.37%'],['IDT','25.37 dB','0.8958','92 / 118','84.68%']],60,164,[295,201,189,235,240],72,20);
txt(s,'The oracle measures how much useful information the right view contains.',60,505,1160,105,25);
notes(s,"Q&A · about 35 seconds",["Our practical comparison only uses methods that operate without the clean target. We ran the open-book experiment separately to diagnose whether useful right-view pixels existed. Because each oracle minimizes luminance error under its own output constraints, PSNR is the metric that benefits most directly. IDT has higher SSIM and preserves more lines than either oracle; it ties the fusion oracle on retained boxes."],['zed2-clean-disparity-fusion-v1/records.json']);
s=page('Q&A   Do we need a learned droplet detector?');
table(s,[['89 validation pairs','Share of valid pixels','Right view closer'],['Right-view weight = 0','95.33%','33.0%'],['Right-view weight > 0.75','0.16%','96.3%']],60,165,[452,370,338],87,20);
txt(s,'High weights usually identified the better view.\nVery few pixels received a high weight.',60,492,1150,135,25);
notes(s,"Q&A · about 40 seconds",["We have not established that learning is necessary. On a separate validation split of 89 pairs, a right-view weight above 0.75 meant the right pixel was closer to the clean target 96.3 percent of the time. But only 0.16 percent of valid pixels received such a high weight. The rule already identifies some good candidates; the harder part is extending that judgment to more of the image."],['zed2-weight-val89-v1/records.json']);
await (await PresentationFile.exportPptx(p)).save(path.join(dir,'Rain - Li GFF Cases.pptx'));
const b=await p.export({slide:p.slides.items[4],format:'png',scale:1});
await fs.writeFile(path.join(dir,'li-gff-cases.png'),new Uint8Array(await b.arrayBuffer()));
