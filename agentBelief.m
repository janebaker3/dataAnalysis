function [belief, llr_seq] = agentBelief(td, eyePos, H, ...
    visualFieldRadius, left, right, distStd)

    belief    = zeros(length(td), 1);
    llr_seq   = zeros(length(td), 1);
    targetPos = [td.targetX]';
    eyePos    = eyePos(:);

    % Normalizers for the truncated target distributions.
    zLeft  = normcdf(right, left,  distStd) - normcdf(left, left,  distStd);
    zRight = normcdf(right, right, distStd) - normcdf(left, right, distStd);

    % Identify visible and unseen targets only when gaze is known.
    valid = isfinite(eyePos) & isfinite(targetPos);
    seen = valid & abs(eyePos - targetPos) <= visualFieldRadius;
    unseen = valid & ~seen;

    % If seen, use the observed target's position as usual.
    probLeft  = normpdf(targetPos(seen), left,  distStd) ./ zLeft;
    probRight = normpdf(targetPos(seen), right, distStd) ./ zRight;
    llr_seq(seen) = log(probRight ./ probLeft);

    % If unseen, integrate the target probability outside the gaze window.
    lo = min(max(eyePos(unseen) - visualFieldRadius, left), right);
    hi = min(max(eyePos(unseen) + visualFieldRadius, left), right);

    pUnseenLeft = (normcdf(lo, left, distStd) ...
        - normcdf(left, left, distStd) ...
        + normcdf(right, left, distStd) ...
        - normcdf(hi, left, distStd)) ./ zLeft;

    pUnseenRight = (normcdf(lo, right, distStd) ...
        - normcdf(left, right, distStd) ...
        + normcdf(right, right, distStd) ...
        - normcdf(hi, right, distStd)) ./ zRight;

    llr_seq(unseen) = log(pUnseenRight ./ pUnseenLeft);

    % Invalid gaze is not an observation of absence: LLR stays zero.

    % Original hazard-rate belief update (unchanged).
    if isempty(td), return; end
    probSwitch = (1-H) / H;
    belief(1)  = llr_seq(1);

    for f = 2:length(td)
        prevBelief = belief(f-1);
        prior      = prevBelief ...
                   + log(probSwitch + exp(-prevBelief)) ...
                   - log(probSwitch + exp( prevBelief));
        belief(f)  = prior + llr_seq(f);
    end
end
