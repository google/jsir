// Small values are folded.
1n << 10n;
// Results too large to represent are left unfolded.
1n << 1048575n;
1n << 10000000000000n;
