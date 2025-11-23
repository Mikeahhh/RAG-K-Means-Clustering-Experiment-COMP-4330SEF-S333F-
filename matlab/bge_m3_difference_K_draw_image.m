clc; clear; close all;

% === 想要可视化的 K 值范围 ===
K_values = 5:14;   % 或者你想要的任意 K 列表

for K = K_values
    fprintf('\n============================\n');
    fprintf('绘制 K = %d 的 3D 语义聚类图...\n', K);
    fprintf('============================\n');

    % === 1. 针对当前 K 读取对应 CSV ===
    % 假设文件名形如：bge_m3_docx_embeddings_clusters_K5.csv
    filename = sprintf('bge_m3_docx_embeddings_clusters_K%d.csv', K);

    if ~isfile(filename)
        warning('文件 %s 不存在，跳过该 K。', filename);
        continue;
    end

    data = readtable(filename, 'TextType','string');

    x = data.x;
    y = data.y;
    z = data.z;
    labels = data.cluster;
    texts = data.text;
    cluster_labels = data.cluster_label;

    clusterIDs = unique(labels);
    clusterCount = numel(clusterIDs);
    uniqueTags = cell(clusterCount,1);

    for i = 1:clusterCount
        cid = clusterIDs(i);
        first_idx = find(labels == cid, 1, 'first');
        if ~isempty(first_idx)
            clabel = cluster_labels(first_idx);
            if strlength(clabel) > 40
                clabel = extractBefore(clabel, 40) + " …";
            end
            uniqueTags{i} = sprintf('C%d: %s', cid, clabel);
        else
            uniqueTags{i} = sprintf('Cluster %d', cid);
        end
    end

    fprintf('📊 K = %d: 已加载 %d 条文本，共 %d 个语义簇。\n', ...
            K, height(data), clusterCount);

    % === 2. 创建图形 ===
    fig = figure('Color',[1 1 1], ...
                 'Name',sprintf('3D Semantic Map (K = %d)', K), ...
                 'NumberTitle','off', ...
                 'Position',[50 50 1400 850]);

    ax = axes('Parent',fig);
    ax.Color = [1 1 1];
    ax.GridColor = [0.6 0.6 0.6];
    ax.XColor = [0.2 0.2 0.2];
    ax.YColor = [0.2 0.2 0.2];
    ax.ZColor = [0.2 0.2 0.2];
    ax.FontSize = 12;
    ax.LineWidth = 1.0;
    hold(ax,'on');
    view(35,25); axis vis3d; grid on; box on;

    % === 3. 配色 + 散点 ===
    baseColors = lines(clusterCount);
    sz = 70;
    alphaVal = 0.9;
    scatterHandles = gobjects(clusterCount,1);

    for i = 1:clusterCount
        idx = labels == clusterIDs(i);
        scatterHandles(i) = scatter3(ax,x(idx),y(idx),z(idx),sz,baseColors(i,:),...
            'filled','MarkerFaceAlpha',alphaVal,'MarkerEdgeColor',[0.1 0.1 0.1],...
            'MarkerEdgeAlpha',0.6);
    end

    xlabel(ax,'t-SNE 1','FontSize',14,'FontWeight','bold','Color',[0.1 0.1 0.1]);
    ylabel(ax,'t-SNE 2','FontSize',14,'FontWeight','bold','Color',[0.1 0.1 0.1]);
    zlabel(ax,'t-SNE 3','FontSize',14,'FontWeight','bold','Color',[0.1 0.1 0.1]);

    title(ax,sprintf('DOCX Semantic Clusters (BAAI/bge-m3 + t-SNE, K = %d)', K), ...
          'FontSize',18,'FontWeight','bold','Color',[0.05 0.05 0.05]);

    % === 4. 坐标轴范围 ===
    m = 0.1;
    xr = max(x) - min(x);
    yr = max(y) - min(y);
    zr = max(z) - min(z);

    xlim([min(x) - xr * m, max(x) + xr * m]);
    ylim([min(y) - yr * m, max(y) + yr * m]);
    zlim([min(z) - zr * m, max(z) + zr * m]);

    % === 5. 抽样文本标签 ===
    N = height(data);
    TARGET_LABELS = 10;
    step = max(1, round(N / TARGET_LABELS));

    for i = 1:step:N
        thisText = texts(i);
        if strlength(thisText) > 60
            thisText = extractBefore(thisText, 60) + " …";
        end

        text(x(i),y(i),z(i), thisText, ...
            'FontSize',10,'FontWeight','bold','Interpreter','none',...
            'HorizontalAlignment','left','VerticalAlignment','bottom',...
            'Color',[0 0 0],...
            'BackgroundColor',[1 1 0.8],...
            'Margin',2,'EdgeColor',[0.8 0.8 0.4]);
    end

    % === 6. 图例 ===
    lgd = legend(scatterHandles, uniqueTags, 'Location','eastoutside', ...
                 'FontSize',11,'Box','on');
    set(get(lgd,'Title'),'String','📘 Clusters','FontWeight','bold');

    drawnow;

    % === 7. 交互 ===
    rotate3d(fig,'on');
    dcm = datacursormode(fig);
    set(dcm,'Enable','on');
    set(dcm,'DisplayStyle','datatip');
    set(dcm,'UpdateFcn',@(obj,event)showTextTip(event,x,y,z,texts));

    fprintf('✅ K = %d 绘制完成：点击任意点可显示原文。\n', K);

    % === 8. 可选：自动保存图片 ===
    outName = sprintf('semantic_clusters_K%d.png', K);
    exportgraphics(fig, outName, 'Resolution', 200);
    fprintf('💾 已保存为 %s\n', outName);
end


% ==============================================================
% Data Tip 函数
% ==============================================================
function txt = showTextTip(event,x,y,z,texts)
    pos = get(event,'Position');
    idx = find(abs(x - pos(1)) < 1e-9 & ...
               abs(y - pos(2)) < 1e-9 & ...
               abs(z - pos(3)) < 1e-9, 1);

    if ~isempty(idx)
        content = strip(texts(idx));
        if strlength(content) > 200
            content = extractBefore(content,200) + " …";
        end
        txt = {['📄 Text: ' char(content)]};
    else
        txt = {sprintf('x: %.2f,  y: %.2f,  z: %.2f',pos)};
    end
end