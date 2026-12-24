# bash completion for voice-clone (install.sh links it into
# ~/.local/share/bash-completion/completions/voice-clone)
_voice_clone_voices() {
    local bin dir f out=()
    bin=$(command -v voice-clone) || return
    dir=$(dirname "$(readlink -f "$bin")")/ref
    for f in "$dir"/*.wav; do
        [ -e "$f" ] || continue
        [[ $f == *.breaths.wav ]] && continue
        f=${f##*/}
        out+=("${f%.wav}")
    done
    printf '%s\n' "${out[@]}"
}

_voice_clone() {
    local cur prev words cword
    _init_completion || return

    local cmds="say add train breaths list rename remove default"
    local say_opts="-r --ref -m --model -l --lang -o --out -f --force -n --takes -p --play --pause -e --exaggeration -c --cfg -t --temperature --seed --speed --breath --exclaim --retries --raw --literal --no-breaks --untrained -h --help"
    local train_opts="-m --minutes -h --help"
    local add_opts="-s --start -L --length -d --default -f --force -h --help"
    local langs="ar da de el en es fi fr he hi it ja ko ms nl no pl pt ru sv sw tr zh"
    local media='@(wav|mp3|m4a|ogg|opus|flac|aac|wma|mp4|mkv|webm|mov|WAV|MP3|M4A|OGG|MP4)'

    # which subcommand (if any) was typed
    local cmd="" i
    for ((i = 1; i < cword; i++)); do
        case ${words[i]} in
            say|add|train|breaths|list|ls|rename|mv|remove|rm|default) cmd=${words[i]}; break ;;
            -*) ;;
            *) [ -z "$cmd" ] && cmd=say; break ;;
        esac
    done

    # option arguments
    case $prev in
        -r|--ref)
            COMPREPLY=($(compgen -W "$(_voice_clone_voices)" -- "$cur"))
            _filedir "$media"
            return ;;
        -m|--model)  # -m of 'train' is --minutes
            [ "$cmd" = train ] || COMPREPLY=($(compgen -W "multilingual v3 english turbo" -- "$cur")); return ;;
        -l|--lang)
            COMPREPLY=($(compgen -W "$langs" -- "$cur")); return ;;
        -o|--out)
            _filedir '@(wav|mp3|ogg|opus|flac|m4a)'; return ;;
        --pause|--speed|--breath|-e|--exaggeration|-c|--cfg|-t|--temperature|--seed|--retries|-n|--takes|-s|--start|-L|--length|--minutes)
            return ;;
    esac

    case $cmd in
        "")
            if [[ $cur == -* ]]; then
                COMPREPLY=($(compgen -W "$say_opts" -- "$cur"))
            else
                COMPREPLY=($(compgen -W "$cmds" -- "$cur"))
            fi ;;
        say)
            [[ $cur == -* ]] && COMPREPLY=($(compgen -W "$say_opts" -- "$cur")) ;;
        add)
            if [[ $cur == -* ]]; then
                COMPREPLY=($(compgen -W "$add_opts" -- "$cur"))
            else
                _filedir "$media"
            fi ;;
        train|breaths)  # NAME (a saved voice; train: or a new one), then recordings
            if [[ $cur == -* ]]; then
                [ "$cmd" = train ] || train_opts="-h --help"
                COMPREPLY=($(compgen -W "$train_opts" -- "$cur"))
            elif [ "$prev" = "$cmd" ]; then
                COMPREPLY=($(compgen -W "$(_voice_clone_voices)" -- "$cur"))
            else
                _filedir "$media"
            fi ;;
        remove|rm|default)
            if [[ $cur == -* ]]; then
                COMPREPLY=($(compgen -W "-h --help" -- "$cur"))
            else
                COMPREPLY=($(compgen -W "$(_voice_clone_voices)" -- "$cur"))
            fi ;;
        rename|mv)  # only the old name is a saved voice
            if [[ $cur == -* ]]; then
                COMPREPLY=($(compgen -W "-f --force -h --help" -- "$cur"))
            elif [ "$prev" = "$cmd" ]; then
                COMPREPLY=($(compgen -W "$(_voice_clone_voices)" -- "$cur"))
            fi ;;
    esac
}
complete -F _voice_clone voice-clone
