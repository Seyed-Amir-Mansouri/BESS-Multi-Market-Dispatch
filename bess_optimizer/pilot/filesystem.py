"""Publish complete pilot evidence directories on the same filesystem."""

from time import sleep


def publish_new_directory(staged, output, *, before_publish=None):
    """Retry a transient Windows lock without replacing an earlier result."""
    for delay in (.05, .15, .4, None):
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"Choose a new output directory. {output} already exists.")
        try:
            if before_publish is not None:
                before_publish()
            staged.rename(output)
            return
        except PermissionError as error:
            if getattr(error, "winerror", None) not in (5, 32, 33):
                raise
            if delay is None:
                raise PermissionError(
                    f"Windows could not save {output}. Close programs using that folder or choose a writable local folder."
                ) from error
            sleep(delay)
