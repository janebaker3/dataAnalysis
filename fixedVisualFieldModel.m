% Define participant pool
participantIDs = 1:34;
blocks = 2:7;
stds = [480, 800, 1200];
Hs = [0.003, 0.01];

numBeliefSwitches = zeros(length(participantIDs), length(blocks));
numSourceSwitches = zeros(length(participantIDs), length(blocks));

% model accuracy and prediction quality, one condition per block
agentPart    = nan(length(participantIDs), length(blocks));
agentTask    = nan(length(participantIDs), length(blocks));
avgResiduals = cell(length(participantIDs), length(blocks));
agentBeliefs = cell(length(participantIDs), length(blocks));
agentLLRs = cell(length(participantIDs), length(blocks));

% model comparison
nll = nan(length(participantIDs), length(blocks));

left = 240;
right = 1680;

% Fixed model settings (not fitted)
visualFieldRadius = 30; % pixels to either side of gaze
k = 0; % no fitted parameters

% Set to your preferred existing eye-data exclusion threshold.
% Default 0 introduces no additional percentage-based exclusion.
minValidPct = 0;

numFrames = 3600;

dataDir = '/Users/janebaker/Desktop/triangles/taskData/real data/';

% --- Disagreement analyses ---
allConf = cell(1, length(blocks));
allDisagree = cell(1, length(blocks));
allGazeLeft = cell(1, length(blocks));
allPartLeft = cell(1, length(blocks));
allAgentLeft = cell(1, length(blocks));
allSourceLeft = cell(1, length(blocks));
allBeliefShift = cell(1, length(blocks));
allSourceShift = cell(1, length(blocks));

win = -20:20;   % window around switches
partSwitchMat = cell(1, length(blocks));
sourceSwitchMat = cell(1, length(blocks));

% store subject/block summaries if you want
meanConf_disagree = nan(length(participantIDs), length(blocks));
meanConf_agree    = nan(length(participantIDs), length(blocks));

gazeAlign_participant = nan(length(participantIDs), length(blocks));
gazeAlign_agent       = nan(length(participantIDs), length(blocks));
gazeAlign_source      = nan(length(participantIDs), length(blocks));

% Add necessary toolboxes and analysis scripts to path
addpath(genpath('~/Desktop/triangles/analysis/eeglab2024.2.1/'))
addpath(genpath('../../analysis/'))
dataDir = '/Users/janebaker/Desktop/triangles/taskData/finalData/';

    for p = 1:length(participantIDs)
        pid = participantIDs(p);
        pidStr = sprintf('p%03d', pid);

        % Downsampling factor (ms per downsampled sample). Eyetracker samples at 1000Hz (1ms/sample).
        if pid <= 10
            sr = 1000;
        elseif pid == 35
            sr = 500;
        else
            sr = 2000;
        end

        dsFactor = sr / 20;
        scale = 1000 / sr;

        % Load Task Data for the current participant
        load(fullfile(dataDir, [pidStr '.mat']));

        % Load/parse Eye Data for the current participant
        eyeFile = fullfile(dataDir, [pidStr '_eyeData.mat']);
        ascFile = fullfile(dataDir, [pidStr '.asc']);

        if ~isfile(eyeFile)
            if ~isfile(ascFile)
                fprintf('No eye data found for %s. Skipping.\n', pidStr);
                continue;  % Move to next participant in for loop
            end
            et = parseeyelink(ascFile, eyeFile);
        else
            et = load(eyeFile);
        end

        % Parse eye-tracker messages to find true block start and end timestamps
        msgs = string({et.othermessages.msg});
        start_mask = contains(msgs, "BLOCK_START");
        end_mask   = contains(msgs, "BLOCK_END");

        % Extract the numeric timestamps from the matching messages
        start_cell = regexp(msgs(start_mask), '\d+', 'match', 'once');
        end_cell   = regexp(msgs(end_mask), '\d+', 'match', 'once');

        blockStarts = str2double(start_cell);
        blockEnds   = str2double(end_cell);
        % There are 11 BLOCK_START/END pairs total: the first 5 belong to the
        % training block (ignored here). The 6 experimental blocks correspond
        % to message indices 6-11, i.e. eyeMsgIdx = blockNumber + 4 for
        % data.blockNumber = 2:7.

        eyeData = et.data;
        % Check if data is binocular (more than 5 columns implies left and right eye data present)
        twoEye = size(eyeData, 2) > 5;

        % Calculate spatial references based on target locations
        leftMean = data(1).centers;
        rightMean = data(2).centers;
        middle = mean([leftMean, rightMean]);
        halfRange = (rightMean - leftMean) / 2;

        % Loop through the 6 experimental blocks (data.blockNumber = 2:7)
        for blockNumber = 2:7
            eyeMsgIdx = blockNumber + 4; % maps blockNumber 2-7 -> eye message index 6-11

            if eyeMsgIdx > length(blockStarts) || eyeMsgIdx > length(blockEnds)
                warning('%s: missing BLOCK_START/END for blockNumber %d. Skipping.', pidStr, blockNumber);
                continue;
            end

            bs = blockStarts(eyeMsgIdx);
            be = blockEnds(eyeMsgIdx);

            td = data([data.blockNumber] == blockNumber);
            if isempty(td)
                warning('%s: no task trials found for blockNumber %d. Skipping.', pidStr, blockNumber);
                continue;
            end

            % --- Determine condition index from std/hazard indices (constant within block) ---
            stdHrzIdx = td(1).stdHrzIdx;
            hazardIdx = td(1).hazardIdx;
            stdHrzVal = td(1).stdHrz;
            Hval      = td(1).H;
            condIdx = (stdHrzIdx - 1) * 2 + hazardIdx;
            b = condIdx; % align summaries by experimental condition

            condLabels{condIdx} = sprintf('SD = %.3g, H = %.3g', stdHrzVal, Hval);
            condStdHrz(condIdx) = stdHrzVal;
            condHazard(condIdx) = Hval;

            % Expected number of frames/samples for this block, based on actual trial count
            numFramesBlock = length(td);

            % Mask for this block's raw eye samples
            bmask_raw = (eyeData(:, 1) >= bs & eyeData(:, 1) <= be);

            if ~twoEye
                % Handle Monocular Data
                xR = eyeData(bmask_raw, 2);
                yR = eyeData(bmask_raw, 3);
            else
                % Handle Binocular Data: Extract X coordinates for both eyes
                X = eyeData(bmask_raw, [2, 5]);

                % Clean zero values (lost tracking in one eye) by carrying over the valid eye's data
                X(X(:,1) == 0 & X(:,2) ~= 0, 1) = X(X(:,1) == 0 & X(:,2) ~= 0, 2);
                X(X(:,2) == 0 & X(:,1) ~= 0, 2) = X(X(:,2) == 0 & X(:,1) ~= 0, 1);

                % Average the two eyes to get a single X coordinate stream; zero out Y coordinates
                xR = mean(X, 2);
                yR = zeros(size(xR));
            end

            % Full raw eye data for this block (no fixed-length assumption)
            ed_full = eyeData(bmask_raw, :);

            % --- FIX: POPULATE beliefShift FIELD ---
            % Identify trials where the participant changed their response key
            keys = [td.keyPressed];
            shifts = [false, diff(keys) ~= 0];
            for i = 1:length(td)
                td(i).beliefShift = shifts(i);
            end

            % Detect saccades using velocity/acceleration thresholds (on raw, full-rate data)
            SACs = findSaccadesWithPlots(xR, yR, ...
                'vi_min', 3.0 * scale, ...
                'vp_min', 8.0 * scale, ...
                'd_min', 50, ...
                'a_min', 1.0 * scale^2, ...
                'pad', round(sr * 0.05), ...
                'sr', sr);
            isSacRaw = false(length(xR), 1);
            for i = 1:size(SACs, 1)
                on = SACs(i, 1); off = min(on + SACs(i, 2) - 1, length(isSacRaw));
                isSacRaw(on:off) = true;
            end

            % --- Downsample based on ACTUAL available samples (no fixed-length assumption) ---
            ed_ds_full  = ed_full(1:dsFactor:end, :);
            xP_full     = xR(1:dsFactor:end);
            isSac_full  = isSacRaw(1:dsFactor:end);

            nAvail = min([size(ed_ds_full, 1), length(xP_full), length(isSac_full)]);

            if nAvail ~= numFramesBlock
                warning('%s block %d (%s): %d downsampled samples available, expected %d frames (trial-count based). Aligning by truncation/padding.', ...
                    pidStr, blockNumber, condLabels{condIdx}, nAvail, numFramesBlock);
            end

            % Align to expected frame count (length(td)) so trial-index mapping
            % (nFiltered(f_idx) <-> td(f_idx)) stays valid regardless of small
            % timing discrepancies in the recorded block duration.
            ed_ds = nan(numFramesBlock, size(ed_full, 2));
            xP    = nan(numFramesBlock, 1);
            isSac = false(numFramesBlock, 1);

            nCopy = min(nAvail, numFramesBlock);
            ed_ds(1:nCopy, :) = ed_ds_full(1:nCopy, :);
            xP(1:nCopy)       = xP_full(1:nCopy);
            isSac(1:nCopy)    = isSac_full(1:nCopy);

            % Blink Filter Logic (NaN rows from padding naturally evaluate to
            % false here, which is fine since xP is already NaN for those rows)
            if ~twoEye, isBlink = ed_ds(:, 4) == 0;
            else, isBlink = ed_ds(:, 4) == 0 | ed_ds(:, 7) == 0; end

            % Remove blinks and saccades by setting them to NaN
            filtered = xP; filtered(isSac | isBlink) = nan;

            % Normalize gaze so that -1 is the Left target and +1 is the Right target
            nFiltered = (filtered - middle) / halfRange;

            % --- SAFEGUARD: check valid eye data for this participant/condition ---
            pctValid = 100 * sum(~isnan(nFiltered)) / length(nFiltered);
            pctValidEyeData(condIdx, p) = pctValid;
            validEyeData(condIdx, p) = pctValid >= minValidPct && pctValid > 0;

            if ~validEyeData(condIdx, p)
                fprintf('SKIPPING %s, condition %d (%s): only %.1f%% valid eye data (< %d%%)\n', ...
                    pidStr, condIdx, condLabels{condIdx}, pctValid, minValidPct);
                continue;
            end

            %% Fixed visual-field agent (no parameter optimization)
            % Use the actual hazard and target distribution for this block.
            % Keep all frames in chronological order and use filtered gaze.
            [blockBelief, blockLLR] = agentBelief(td, filtered, Hval, ...
                visualFieldRadius, left, right, stdHrzVal);
            agentBeliefs{p, b} = blockBelief;
            agentLLRs{p, b} = blockLLR;

            % --- accuracy metrics ---
            blockAgentLeft  = blockBelief < 0;
            blockPartLeft   = ([td.keyPressed] == 'F')';
            blockSourceLeft = [td.sourceIsLeft]';

            agentPart(p, b) = mean(blockPartLeft == blockAgentLeft);
            agentTask(p, b) = mean(blockSourceLeft == blockAgentLeft);

            % --- residuals and negative log-likelihood (evaluation only) ---
            choiceProbLeft = 1 ./ (1 + exp(blockBelief));
            residual = double(blockPartLeft) - choiceProbLeft;
            avgResiduals{p, b} = mean(abs(residual));

            choiceProbRight = 1 ./ (1 + exp(-blockBelief));
            choiceProbRight = max(min(choiceProbRight, 1 - 1e-10), 1e-10);
            beliefRight = ([td.keyPressed] == 'J')';
            nll(p, b) = -sum((1 - beliefRight) .* log(1 - choiceProbRight) ...
                + beliefRight .* log(choiceProbRight));

            %% Count switches (block-level)
            beliefLeft = [td.keyPressed] == 'F';
            sourceLeft = [td.sourceIsLeft];

            numBeliefSwitches(p, b) = sum(abs(diff(beliefLeft)));
            numSourceSwitches(p, b) = sum(abs(diff(sourceLeft)));

        end
    end
