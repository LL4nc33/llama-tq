<script lang="ts">
	// the llama-tq pixel face, drawn in its own colours; sized by the class like an icon (size-4, ...)
	import face from '#lib/assets/brand/pixel-face.svg?raw';

	let { class: className = '', style = '' }: { class?: string; style?: string } = $props();
</script>

<span class={['inline-block shrink-0', className]} {style} aria-hidden="true">{@html face}</span>

<style>
	span :global(svg) {
		display: block;
		width: 100%;
		height: 100%;
	}
</style>
