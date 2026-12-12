<script lang="ts">
	// "ON llama-tq": on hover "ON" opens up to "OidaNice"
	let { class: className = '' }: { class?: string } = $props();

	const REVEAL =
		'inline-block max-w-0 overflow-hidden whitespace-nowrap transition-[max-width] duration-300 ease-in-out group-hover:max-w-[2em]';
</script>

<span class={['group inline-flex cursor-default items-baseline select-none', className]}>
	<span>O</span><span class={REVEAL}>ida</span><span>N</span><span class={REVEAL}>ice</span>
	<span class="text-primary/80">&thinsp;llama-tq</span>
</span>
