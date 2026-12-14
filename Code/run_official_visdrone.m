% Native official toolkit, unchanged math; paths and reporting are adapters.
cfg=jsondecode(fileread(getenv('VISDRONE_EVAL_CONFIG')));
addpath(fullfile(cfg.toolkit,'utils'));
addpath(fileparts(getenv('VISDRONE_EVAL_CONFIG')));
gtPath=fullfile(cfg.dataset,'annotations');
imgPath=fullfile(cfg.dataset,'images');
nameImgs=findImageList(gtPath);
assert(length(nameImgs)==548,'Expected official validation images');
result=struct('complete',false,'cases',struct());
for k=1:length(cfg.cases)
    entry=cfg.cases(k);
    fprintf('OFFICIAL START %s\n',entry.name);
    if isfield(entry,'predictions')
        resPath=entry.predictions;
    else
        resPath=fullfile(cfg.output,entry.name);
    end
    [allgt,alldet]=saveAnnoRes(gtPath,resPath,imgPath,length(nameImgs),nameImgs);
    [ap,ap50,ap75,ar1,ar10,ar100,ar500]=calcAccuracy(length(nameImgs),allgt,alldet);
    % This copy only returns otherwise-local AP/AR/evalClass arrays. Verify
    % its seven stock outputs match the unmodified official function exactly.
    [b,b50,b75,r1,r10,r100,r500,AP,AR,evalClass]=calcAccuracy_inspect(length(nameImgs),allgt,alldet);
    assert(max(abs([ap,ap50,ap75,ar1,ar10,ar100,ar500]-[b,b50,b75,r1,r10,r100,r500]))<1e-10);
    classes=unique(evalClass);
    macro=struct('AP50_95',mean(AP(classes,:),'all'),'AP50',mean(AP(classes,1)),...
        'AP75',mean(AP(classes,6)));
    stock=struct('AP50_95',ap,'AP50',ap50,'AP75',ap75,...
        'AR1',ar1,'AR10',ar10,'AR100',ar100,'AR500',ar500);
    counts=struct('ground_truth_after_ignore',sum(cellfun(@(a)size(a,1),allgt)),...
        'detections_after_ignore',sum(cellfun(@(a)size(a,1),alldet)),...
        'evalClass_occurrences',length(evalClass),'unique_classes',length(classes));
    result.cases.(entry.name)=struct('stock',stock,'macro',macro,'per_class',AP,'counts',counts);
    fprintf('OFFICIAL RESULT %s %s\n',entry.name,jsonencode(result.cases.(entry.name)));
    fid=fopen(fullfile(cfg.output,'toolkit_results.json'),'w');
    fprintf(fid,'%s\n',jsonencode(result));fclose(fid);
end
result.complete=true;
fid=fopen(fullfile(cfg.output,'toolkit_results.json'),'w');
fprintf(fid,'%s\n',jsonencode(result));fclose(fid);
disp('OFFICIAL TOOLKIT COMPLETE');
