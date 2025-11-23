%% 读取 Excel 中 4 个 sheet
fileName = 'For_MatLab.xlsx';

T_final = readtable(fileName, 'Sheet', 'avg_final_score');
T_time  = readtable(fileName, 'Sheet', 'avg_time_per_question');
T_sem   = readtable(fileName, 'Sheet', 'avg_semantic');
T_rouge = readtable(fileName, 'Sheet', 'avg_rougeL_f');

%% 从表中取数据

% K（四个表的 K 相同，用其中一个即可）
K = T_final.K;

% ---- final score ----
F_deepseek = T_final.deepseek_final;
F_gptoss   = T_final.gptoss_final;
F_llama    = T_final.llama_final;

% ---- time ----
T_deepseek = T_time.deepseek_time;
T_gptoss   = T_time.gptoss_time;
T_llama    = T_time.llama_time;

% ---- semantic ----
S_deepseek = T_sem.deepseek_sem;
S_gptoss   = T_sem.gptoss_sem;
S_llama    = T_sem.llama_sem;

% ---- rougeL_f（注意列名其实也是 *_sem）----
R_deepseek = T_rouge.deepseek_sem;
R_gptoss   = T_rouge.gptoss_sem;
R_llama    = T_rouge.llama_sem;

%% 图 1：avg_final_score vs K
figure;
plot(K, F_deepseek, '-o', 'LineWidth', 1.5); hold on;
plot(K, F_gptoss,   '-s', 'LineWidth', 1.5);
plot(K, F_llama,    '-^', 'LineWidth', 1.5);
grid on;
xlabel('K');
ylabel('avg\_final\_score');
title('Final Score vs K');
legend({'deepseek-r1:32b', 'gpt-oss:20b', 'llama2-chinese:latest'}, ...
       'Location', 'best');

%% 图 2：avg_time_per_question vs K
figure;
plot(K, T_deepseek, '-o', 'LineWidth', 1.5); hold on;
plot(K, T_gptoss,   '-s', 'LineWidth', 1.5);
plot(K, T_llama,    '-^', 'LineWidth', 1.5);
grid on;
xlabel('K');
ylabel('avg\_time\_per\_question (s)');
title('Average Time per Question vs K');
legend({'deepseek-r1:32b', 'gpt-oss:20b', 'llama2-chinese:latest'}, ...
       'Location', 'best');

%% 图 3：avg_semantic vs K
figure;
plot(K, S_deepseek, '-o', 'LineWidth', 1.5); hold on;
plot(K, S_gptoss,   '-s', 'LineWidth', 1.5);
plot(K, S_llama,    '-^', 'LineWidth', 1.5);
grid on;
xlabel('K');
ylabel('avg\_semantic');
title('Semantic Score vs K');
legend({'deepseek-r1:32b', 'gpt-oss:20b', 'llama2-chinese:latest'}, ...
       'Location', 'best');

%% 图 4：avg_rougeL_f vs K
figure;
plot(K, R_deepseek, '-o', 'LineWidth', 1.5); hold on;
plot(K, R_gptoss,   '-s', 'LineWidth', 1.5);
plot(K, R_llama,    '-^', 'LineWidth', 1.5);
grid on;
xlabel('K');
ylabel('avg\_rougeL\_f');
title('ROUGE-L F Score vs K');
legend({'deepseek-r1:32b', 'gpt-oss:20b', 'llama2-chinese:latest'}, ...
       'Location', 'best');