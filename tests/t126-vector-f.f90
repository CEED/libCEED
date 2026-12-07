!-----------------------------------------------------------------------
      program test
      implicit none
      include 'ceed/fortran.h'

      integer ceed,err
      integer i,x,xcopy,n
      integer*8 aoffset,boffset
      real*8 a(10)
      real*8 b(10)
      real*8 diff
      character arg*32

      call getarg(1,arg)

      call ceedinit(trim(arg)//char(0),ceed,err)

      n=10

      call ceedvectorcreate(ceed,n,x,err)
      call ceedvectorcreate(ceed,n,xcopy,err)

      do i=1,10
        a(i)=10+i
        b(i)=i
      enddo

      aoffset=0
      call ceedvectorsetarray(x,ceed_mem_host,ceed_copy_values,a,aoffset,err)
      boffset=0
      call ceedvectorsetarray(xcopy,ceed_mem_host,ceed_copy_values,b,boffset,err)

      call ceedvectorcopy(x,xcopy,err)

      call ceedvectorgetarrayread(xcopy,ceed_mem_host,b,boffset,err)
      do i=1,10
        diff=b(i+boffset)-(10.0+i)
        if (abs(diff)>1.0D-15) then
! LCOV_EXCL_START
          write(*,*) 'Error copying values at index ',i,' copied: ',b(i+boffset),' error: ',diff
! LCOV_EXCL_STOP
        endif
      enddo
      call ceedvectorrestorearrayread(xcopy,b,boffset,err)

      call ceedvectordestroy(x,err)
      call ceedvectordestroy(xcopy,err)
      call ceeddestroy(ceed,err)

      end
!-----------------------------------------------------------------------
