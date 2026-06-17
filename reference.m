function [correctedIGMs, phi_f0, phi_dfr, fs_new] = selfCorrectIGMs(IGMs,dfr,fs,method)
%This function applies the self-correction algorithm described in [1] to a
%sequence of dual-comb interferograms (IGMs). It estimates and cancels both
%the time-varying frequency offset and frequency spacing of the resulting 
%radio-frequency (RF) comb. This algorithm is best suited to correct slow 
%fluctuations, i.e. slower than dfr/2. A discussion on the limits of the 
%algorithm is given in [2].
%
%The function expects an IGM sequence in the form of a pulse train, but it
%can be adapted to accept any form of quasi-periodic IGM sequence. It also
%expects that the IGM sequence was band-pass filtered such that a single RF
%comb alias remains. This comb alias should be fully contained in a single
%Nyquist zone, falling to zero at f=0 and f=fr/2.
%
%At some steps of the algorithms, the function displays a figure and asks
%the user to make a verification and/or to enter a parameter to continue.
%
%Inputs
%IGMs: sequence of dual-comb interferograms to be corrected (band-pass filtered)
%dfr: estimated repetition rate difference between the optical combs [Hz] (also corresponds to the IGMs' repetition rate)
%fs: sampling frequency [Sa/s]
%method: estimation method. Use either 'phase' or 'frequency'.
%       - Use 'frequency' if the carrier frequency noise PSD is at a high level and mostly bandlimited in f=[0 dfr/2]
%       - Use 'phase' if the carrier frequency noise PSD is at a low level and broadband
%
%Outputs
%correctedIGMs: corrected sequence of dual-comb interferograms
%phi_f0: phase signal that was used to correct the RF comb's offset [rad]
%phi_dfr: phase signal that was used to correct the RF comb's spacing [rad]
%fs_new: new sampling rate after resampling [Sa/s]
%
%
%References
%[1] Hebert, N. B., Genest, J., Deschenes, J. D., Bergeron, H., Chen, G. Y., Khurmi, C., & Lancaster, D. G. (2017). Self-corrected chip-based dual-comb spectrometer. Optics Express, 25(7), 8168-8179.
%[2] Hebert, N. B., Michaud-Belleau, V., Deschenes, J. D., & Genest, J. (2019) Self-Correction Limits in Dual-Comb Interferometry. Journal of Quantum Electronics, 55(4), 1-11.
%
%Patent pending WO2018102915A1
%Copyright 2018, Nicolas Bourbeau Hebert
%% Pre-condition the signal
if (strcmp(method,'frequency') | strcmp(method,'phase')) == 0
    error('Unknown estimation method. Use either: ''phase'' or ''frequency''.')
end
IGMs = IGMs - mean(IGMs);
IGMs = hilbert(IGMs);
IGMs = IGMs/max(IGMs);
IGMs = IGMs(:).';
N = numel(IGMs);
%% Find approximate location of each IGM
%Find a first IGM (rough estimation)
ptsPerIGM = round(fs/dfr/2)*2;
[~,idxmid] = max(abs(IGMs(round(ptsPerIGM/2):round(3*ptsPerIGM))));
idxmid = idxmid + (round(ptsPerIGM/2)-1);
%Estimate the temporal width of the IGM peaks
idx1 = find(abs(IGMs(idxmid-ptsPerIGM/2:idxmid+ptsPerIGM/2))>0.5, 1, 'first');
idx2 = find(abs(IGMs(idxmid-ptsPerIGM/2:idxmid+ptsPerIGM/2))>0.5, 1, 'last');
FWHM = idx2-idx1; %Rough estimation of the FWHM
%Define half width for the observation window
%A single IGM peak should fit completety in the window, falling
%to zero before reaching the bounds of the window.
winHW = 3*FWHM;
if winHW > ptsPerIGM/2
    winHW = ptsPerIGM/2;
end
%Confirm with user the duration of the observation window
figure
plot(abs(IGMs(idxmid-winHW:idxmid+winHW)))
title('Windowed IGM')
x = 0;
while x~=1
    x = input('Confirm if the width of the observation window is appropriate.\nEnter a multiplicative factor to adjust the width or enter 1 to continue. ');
    winHW = round(winHW*x);
    close
    figure
    plot(abs(IGMs(idxmid-winHW:idxmid+winHW)))
    title('Windowed IGM')
end
%Total length of the observation window
n = 2*winHW+1;
%Find approximate location of each IGM using the matched-filtered IGMs
MF = conj(fliplr(IGMs(idxmid-winHW:idxmid+winHW)));
IGMs_MF = abs(fftfilt(MF,IGMs));
IGMs_MF = IGMs_MF/max(IGMs_MF);
%Ask user to enter a vertical threshold for the findpeaks function.
figure
plot(abs(IGMs_MF(1:5*ptsPerIGM)))
hold all
line([1 5*ptsPerIGM],[0.5 0.5],'Color','red','LineStyle','--')
title('Matched-filtered and normalized IGMs (only the first few IGMs are shown)')
threshold = input('Enter a vertical threshold to help locate the IGMs (suggestion: 0.5): ');
[~, locs] = findpeaks(IGMs_MF,'MinPeakDistance',(3/4)*ptsPerIGM,'MinPeakHeight',threshold);
locs = locs - winHW;
clear IGMs_MF
%Confirm with user if the approximate location of each IGM appears correct
figure
plot(diff(locs)-mean(diff(locs)))
xlabel('IGM number')
ylabel('Deviation from the average distance')
title('Distance found between consecutive IGMs - average distance')
x = input('Confirm if the IGMs were located correctly (y/n)? ','s');
if strcmp(x,'n')
    error('Could not locate all IGMs correctly')
else
    fprintf('Continuing...\n')
end
%Cut data 1/2 IGM after the location of the last found IGM
if locs(end)+round(mean(diff(locs)/2)) < N
    IGMs = IGMs(1:locs(end)+round(mean(diff(locs)/2)));
    N = numel(IGMs);
end
%% Remove carrier frequency of the first IGM
%Define first IGM
IGM1 = IGMs(locs(1)-winHW:locs(1)+winHW);
%Use the first IGM's autocorrelation to get rid of the contribution of dispersion on the temporal phase
IGM1_xc = xcorr(IGM1,'coeff');
IGM1_xc = IGM1_xc(n-3*FWHM:n+3*FWHM);
%Find points with enough signal. Ask user to enter a vertical threshold.
figure
plot(abs(IGM1_xc))
hold all
line([1 numel(IGM1_xc)],[0.1 0.1],'Color','red','LineStyle','--')
title('Normalized autocorrelation of the first IGM')
threshold_xc = input('Enter a vertical threshold to estimate the first IGM''s carrier\nfrequency where SNR is sufficient (suggestion: 0.1): ');
idxList = find(abs(IGM1_xc)>threshold_xc);
%Compute phase slope
slope = polyfit(idxList,unwrap(angle(IGM1_xc(idxList))),1);
slope(2) = [];
%Round slope to an integer multiple of dfr
slope = round(slope/(2*pi/mean(diff(locs))))*(2*pi/mean(diff(locs)));
%Remove carrier from the full IGM signal
IGMs = IGMs.*exp(-1j*slope*(0:N-1));
%% Estimation of carrier noise
switch method
    case 'frequency'
        [phi_f0, phi_dfr] = estimateFrequency(IGMs,locs,winHW,N,n,fs);
    case 'phase'
        [phi_f0, phi_dfr] = estimatePhase(IGMs,locs,winHW,N,n);
end
%% Frequency offset correction
fprintf('Correcting frequency offset fluctuations \n');
%This steps removes fluctuations on the frequency offset
IGMs = IGMs.*exp(-1j*phi_f0);
%% Frequency spacing correction
fprintf('Correcting frequency spacing fluctuations \n');
%Resample the data on a grid where dfr is constant
%Keep an integer number of IGMs
Nigms=numel(locs);
ptsPerIGM = round(N/Nigms);
new_grid = linspace(floor(phi_dfr(1)/2/pi)+1/2,ceil(phi_dfr(end)/2/pi)-1/2-1/ptsPerIGM,ptsPerIGM*Nigms);
IGMs = interp1(phi_dfr/2/pi,IGMs,new_grid,'spline',0);
clear new_grid
N_new = numel(IGMs);
fs_new = fs*N_new/N;
%% Prepare to output data
correctedIGMs = IGMs;
phi_f0 = phi_f0 + slope*(0:N-1);
clear IGMs
fprintf('Done \n');
end
%%
function [phi_f0, phi_dfr] = estimateFrequency(IGMs,locs,winHW,N,n,fs)
%% Perform a search for the maximum of the ambiguity function for each IGM
%Pattern signal to compute ambiguity function (first IGM peak of the sequence)
pattern = IGMs(locs(1)-winHW:locs(1)+winHW);
%Define normalized time vector
t_n = (0:n-1)/n;
%Define normalized frequency vector for DC-shifted spectrum
f_n = [(0:(n-1)/2)/n (-(n-1)/2:-1)/n];
%Search for the maximum of the ambiguity function for each IGM in the
%sequence by optimization.
f0 = zeros(1,numel(locs));
locs_offset = zeros(1,numel(locs));
phi = zeros(1,numel(locs));
for k = 2:numel(locs)
    
    IGM = IGMs(locs(k)-winHW:locs(k)+winHW);
    
    %Define initial guess for nonlinear optimization
    if k == 2
        optim_delta = [0, 0];
    end
    
    %Non-linear optimization (use previous optimal point as a first guess)
    ambiguityF = @(delta) sum(pattern.*conj(ifft(fft(IGM.*exp(-1j*2*pi*delta(1)*t_n)).*exp(-1j*2*pi*delta(2)*f_n))));
    
    optim_delta = fminsearch(@(delta) -abs(ambiguityF(delta)), optim_delta);
    %     optim_delta2 = fminsearch(@(delta) -abs(ambiguityF(delta)), [0,0]);
    %     if abs(ambiguityF(optim_delta1))>abs(ambiguityF(optim_delta2))
    %         optim_delta = optim_delta1;
    %     else
    %         optim_delta = optim_delta2;
    %     end
    
    %Remember optimal point
    f0(k) = optim_delta(1)*fs/n; %Frequency offset of IGM number k [Hz]
    locs_offset(k) = optim_delta(2); %Time offset of IGM number k [pts]
    phi(k) = angle(ambiguityF(optim_delta)); %Phase at maximum of the ambiguity function [rad]
    
    fprintf(['Analyzing IGM number ', num2str(k), ' on ', num2str(numel(locs)), '\n']);
end
%True position of each IGM peak
true_locs = locs-locs_offset;
%% Build correction vectors for the frequency shift and spacing
fprintf('Building correction signals \n');
%Interpolated phase vector for dfr (fluctuations of the frequency spacing)
phi_dfr = interp1(true_locs,(0:numel(true_locs)-1)*2*pi,1:N,'spline');
%Phase vector for integrated f0 at ZPDs (fluctuations of the frequency offset integrating to obtain phase data)
phi_f0_ZPDs = 2*pi*cumtrapz(true_locs/fs,f0);
%% Unwrap phi with the help of phi_f0_ZPDs
%To unwrap phi (at max of ambiguity function), we need to use:
%Phase phi (at max of ambiguity function) + phase from integrated frequency offset at ZPDs (phi_f0_ZPDs) -
%phase offset coming from the calculation of the ambiguity function
phi_calcAmbg = 2*pi*f0/fs.*(winHW-locs_offset);
phi_uw = unwrap(phi+phi_f0_ZPDs-phi_calcAmbg);
%If there are potential unwrap errors, try removing a slope equal to a fraction
%of the repetition rate difference in order to center the mode closest to DC
if max(abs(diff(detrend(phi_uw))))>3*pi/4
    pp = polyfit(1:numel(phi_dfr),phi_dfr,1);
    
    for k = 1:99
        p = [pp(1)*k/100 0];
        phi_uw = unwrap(phi+phi_f0_ZPDs-phi_calcAmbg-polyval(p,true_locs))+polyval(p,true_locs);
        stdPhasediff(k) = std(diff(detrend(phi_uw)));
    end
    
    [~,k_best] = min(stdPhasediff);
    p = [pp(1)*k_best/100 0];
    phi_uw = unwrap(phi+phi_f0_ZPDs-phi_calcAmbg-polyval(p,true_locs))+polyval(p,true_locs);
    if max(abs(diff(detrend(phi_uw))))>3*pi/4
        %If potential unwrap errors, notify user that unwrapping was not
        %successful.
        warning('Phase unwrap unsuccessful: potential unwrap errors! Consider increasing dfr, reducing the carrier frequency noise PSD, or chirping the IGMs to increase their duration.')
        figure
        plot(diff(detrend(phi_uw)))
        xlabel('IGM number')
        ylabel('Phase difference [rad]')
        title('Phase difference between consecutive IGMs after unwrapping attempt')
    end
end
%Remove phi_f0_ZPDs now that the unwrap is done.
phi_uw = phi_uw - phi_f0_ZPDs;
%Interpolate the unwrapped phase data
phi_f0 = -interp1(true_locs,phi_uw,1:N,'spline');
end
%%
function [phi_f0, phi_dfr] = estimatePhase(IGMs,locs,winHW,N,n)
%% Perform a search for the maximum of the cross-correlation function for each IGM
%Pattern signal to compute cross-correlation function (first IGM peak of the sequence)
pattern = IGMs(locs(1)-winHW:locs(1)+winHW);
%Define normalized frequency vector for DC-shifted spectrum
f_n = [(0:(n-1)/2)/n (-(n-1)/2:-1)/n];
%Search for the maximum of the cross-correlation function for each IGM in the
%sequence by optimization.
locs_offset = zeros(1,numel(locs));
phi = zeros(1,numel(locs));
for k = 2:numel(locs)
    
    IGM = IGMs(locs(k)-winHW:locs(k)+winHW);
    
    %Define initial guess for nonlinear optimization
    if k == 2
        optim_delta = 0;
    end
    
    %Non-linear optimization (use previous optimal point as a first guess)
    ambiguityF = @(delta) sum(pattern.*conj(ifft(fft(IGM).*exp(-1j*2*pi*delta*f_n))));
    
    optim_delta = fminsearch(@(delta) -abs(ambiguityF(delta)), optim_delta);
    %     optim_delta2 = fminsearch(@(delta) -abs(ambiguityF(delta)), 0);
    %     if abs(ambiguityF(optim_delta1))>abs(ambiguityF(optim_delta2))
    %         optim_delta = optim_delta1;
    %     else
    %         optim_delta = optim_delta2;
    %     end
    
    %Remember optimal point
    locs_offset(k) = optim_delta; %Time offset of IGM number k [pts]
    phi(k) = angle(ambiguityF(optim_delta)); %Phase at maximum of the ambiguity function [rad]
    
    fprintf(['Analyzing IGM number ', num2str(k), ' on ', num2str(numel(locs)), '\n']);
end
%True position of each IGM peak
true_locs = locs-locs_offset;
%% Build correction vectors for the frequency shift and spacing
fprintf('Building correction signals \n');
%Interpolated phase vector for dfr (fluctuations of the frequency spacing)
phi_dfr = interp1(true_locs,(0:numel(true_locs)-1)*2*pi,1:N,'spline');
%Unwrap the phase vector for phi (fluctuations of the phase offset)
phi_uw = unwrap(phi);
%If there are potential unwrap errors, try removing a slope equal to a fraction
%the repetition rate difference in order to center the mode closest to DC
if max(abs(diff(detrend(phi_uw))))>3*pi/4
    
    pp = polyfit(1:numel(phi_dfr),phi_dfr,1);
    
    for k = 1:99
        p = [pp(1)*k/100 0];
        phi_uw = unwrap(phi-polyval(p,true_locs))+polyval(p,true_locs);
        stdPhasediff(k) = std(diff(detrend(phi_uw)));
    end
    
    [~,k_best] = min(stdPhasediff);
    p = [pp(1)*k_best/100 0];
    phi_uw = unwrap(phi-polyval(p,true_locs))+polyval(p,true_locs);
    if max(abs(diff(detrend(phi_uw))))>3*pi/4
        %If potential unwrap errors, notify user that unwrapping was not
        %successful.
        warning('Phase unwrap unsuccessful: potential unwrap errors! Consider increasing dfr, reducing the carrier frequency noise PSD, or chirping the IGMs to increase their duration.')
        figure
        plot(diff(detrend(phi_uw)))
        hold on
        xlabel('IGM number')
        ylabel('Phase difference [rad]')
        title('Phase difference between consecutive IGMs after unwrapping attempt')
        
        
        %Ask the user if he wants to try a robust phase unwrapping method
        %(assumes that the instantaneous frequency should be smooth)
        x = input('Try the robust phase unwrapping method (assumes that the instantaneous frequency should be smooth) (y/n)? ','s');
        if strcmp(x,'n')
            fprintf('Skipping robust phase unwrapping...\n')
        else
            q = input('Enter a smoothing parameter for the instantaneous frequency (number of samples to average) (suggestion: 5): ');
            
            phi_uw = phi_uw-polyval(p,true_locs);
            dphi = diff(phi_uw);
            for k = 2:numel(dphi)
                if k <= q
                    dphi(k) = dphi(k) + (round((mean(dphi(1:k-1))-dphi(k))/(2*pi)))*2*pi;
                else
                    dphi(k) = dphi(k) + (round((mean(dphi(k-q:k-1))-dphi(k))/(2*pi)))*2*pi;
                end
            end
            phi_uw = cumsum([phi_uw(1) dphi]);
            phi_uw = phi_uw+polyval(p,true_locs);
            
            plot(diff(detrend(phi_uw)))
            xlabel('IGM number')
            ylabel('Phase difference [rad]')
            title('Phase difference between consecutive IGMs after ROBUST unwrapping attempt')
            drawnow
        end
        
        hold off
    end
end
%Interpolate the unwrapped phase data
phi_f0 = -interp1(true_locs,phi_uw,1:N,'spline');
end